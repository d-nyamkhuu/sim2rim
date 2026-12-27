"""Preview sampled player motion in Blender Workbench, without rig or texture assets.

Run as a separate Python process with bpy, an OpenGL display and FFmpeg.
Use either a prepared clip directory or the same inputs as sim2rim.bridge.simulate.
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from sim2rim.engine.timeline import J, JOINTS
from sim2rim.core.court import get_court

_FIELDS = ("joints", "ball_pos", "ball_quat")
_WIDTH, _HEIGHT = 960, 540


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="Output .mp4")
    p.add_argument("--clip", type=Path, help="Prepared clip directory with scene.json and gt.npz")
    p.add_argument("--actors", type=int, nargs="+", help="Track first actor, draw others in slate (default first two, if present)")
    p.add_argument("--first", type=int, default=0, help="First frame (zero-based)")
    p.add_argument("--frames", type=int, help="Exact number of frames to include")
    p.add_argument("--view", choices=("side", "oblique", "wide"), default="side", help="Track the player or lock a wide sideline camera")
    sim = p.add_argument_group("Direct simulation only")
    sim.add_argument("--start")
    sim.add_argument("--outcome")
    sim.add_argument("--seed", type=int)
    sim.add_argument("--duration", type=float)
    sim.add_argument("--fps", type=float)
    sim.add_argument("--court")
    sim.add_argument("--environment", choices=("arena", "gym", "practice", "outdoor"))
    sim.add_argument("--hand", choices=("left", "right", "random"))
    sim.add_argument("--defense")
    return p


def load_motion(args):
    """Keep the recorded sampling grid and joint coordinates, including in sliced clips."""
    options = {
        k: getattr(args, k)
        for k in ("start", "outcome", "seed", "duration", "fps", "court", "hand", "defense", "environment")
        if getattr(args, k) is not None
    }
    if args.clip is not None:
        if options:
            raise ValueError("Use the prepared clip's own simulation settings, including fps")
        scene = json.loads((args.clip / "scene.json").read_text())
        court, fps = get_court(scene["court"], scene.get("hoop", {}).get("board_shape", "rect")), float(scene["fps"])
        with np.load(args.clip / "gt.npz", allow_pickle=False) as archive:
            data = {k: archive[k] for k in _FIELDS}
    else:
        from sim2rim.bridge import simulate
        from sim2rim.pipeline import sample_board_shape

        opts = dict(seed=1, duration=6.0, fps=24.0, court="nba", start="halfcourt", environment="arena")
        if "outcome" in options:
            options["outcomes"] = [options.pop("outcome")]
        opts.update(options)
        result = simulate(**opts, board_shape=sample_board_shape(opts["seed"], opts["environment"]))
        court, fps = result["court"], result["fps"]
        data = {k: np.stack([f[k] for f in result["frames"]]).astype(np.float32) for k in _FIELDS}

    j = data["joints"]
    if j.ndim != 4 or j.shape[2:] != (len(JOINTS), 3) or data["ball_pos"].shape != (len(j), 3) or data["ball_quat"].shape != (len(j), 4):
        raise ValueError("Expected synchronized frame, player, joint and ball arrays")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive, finite fps")
    first = args.first
    end = len(j) if args.frames is None else first + args.frames
    if not 0 <= first < end <= len(j):
        raise ValueError(f"Requested frames outside [0, {len(j)}) or empty")
    actors = args.actors if args.actors is not None else list(range(min(2, j.shape[1])))
    if not actors or len(set(actors)) != len(actors) or min(actors) < 0 or max(actors) >= j.shape[1]:
        raise ValueError(f"Choose distinct actors in [0, {j.shape[1]})")
    data = {k: v[first:end] for k, v in data.items()}
    data["joints"] = data["joints"][:, actors]
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Motion contains non-finite samples")
    return data, court, fps


def camera(data, court, view, fps):
    """Look at the player's smoothed path, or use a fixed sideline view of the entire play."""
    from scipy.ndimage import gaussian_filter1d

    joints = data["joints"]
    if view == "wide":
        # Include the hoop(s) on every half visited by the ball. Bound the
        # projected height too, because the sideline view looks down slightly.
        offset = np.array([0.0, -14.0, 3.3])
        up = np.array([0.0, offset[2], -offset[1]]) / np.linalg.norm(offset)
        ball = data["ball_pos"]
        boards = [
            (court.backboard_x(side), y, z)
            for side in (-1, 1)
            if (side * ball[:, 0] >= 0).any()
            for y in (-court.backboard_width / 2, court.backboard_width / 2)
            for z in (0.0, court.backboard_bottom + court.backboard_height)
        ]
        points = np.vstack((joints.reshape(-1, 3), ball, boards))
        target = (points.max(axis=0) + points.min(axis=0)) / 2
        height = (points - target) @ up
        target += up * (height.max() + height.min()) / 2
        width = max(9.0, np.ptp(points[:, 0]) + 1.6, (np.ptp(height) + 1.0) * _WIDTH / _HEIGHT)
        return np.tile(target, (len(joints), 1)), offset, width
    follow = gaussian_filter1d(joints[:, 0, J["pelvis"], :2], sigma=fps / 6.0, axis=0)
    offset = np.array([-3.2, -6.5, 0.81] if view == "oblique" else [-1.3, -7.2, 0.78])
    return np.column_stack((follow, np.full(len(joints), 1.43))), offset, None


def sphere(color):
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10)
    obj = bpy.context.object
    obj.color = (*color, 1.0)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def box(position, half_size, color):
    import bpy

    bpy.ops.mesh.primitive_cube_add(location=position)
    obj = bpy.context.object
    obj.scale = half_size
    obj.color = (*color, 1.0)


def ring(position, radius, color, thickness=0.014):
    import bpy

    bpy.ops.mesh.primitive_torus_add(major_radius=radius, minor_radius=thickness, major_segments=60, minor_segments=6, location=position)
    obj = bpy.context.object
    obj.color = (*color, 1.0)
    return obj


def floor(court):
    """Reference lines show horizontal speed and foot sliding on either end of the floor."""
    line = (0.88, 0.86, 0.77)
    red = (0.88, 0.18, 0.03)
    box((0, 0, -0.1), (30, 30, 0.1), (0.57, 0.50, 0.41))
    for x in range(-15, 16):
        box((x, 0, 0.0001), (0.003, 12.0, 0.001), (0.42, 0.36, 0.31))
    for side in (-1, 1):
        bx = court.basket_x(side)
        end = side * court.half_length
        ft = end - side * court.ft_line_from_baseline
        lane = (end + ft) / 2.0
        depth = court.ft_line_from_baseline / 2.0
        half = court.lane_width / 2.0
        box((lane, 0, 0.002), (depth, half, 0.001), (0.39, 0.42, 0.4))
        for y in (-half, half):
            box((lane, y, 0.004), (depth, 0.022, 0.001), line)
        box((ft, 0, 0.004), (0.022, half, 0.001), line)
        box((end, 0, 0.004), (0.022, court.half_width, 0.001), line)
        ring((ft, 0, 0.01), court.ft_circle_radius, line)
        board = court.backboard_x(side)
        h = court.backboard_height / 2.0
        if court.board_shape == "fan":
            import bpy

            corners = [(board, y, z) for y, z in court.fan_profile()]
            mesh = bpy.data.meshes.new("Fan board")
            mesh.from_pydata(corners, [], [list(range(len(corners)))])
            obj = bpy.data.objects.new("Board", mesh)
            bpy.context.scene.collection.objects.link(obj)
            obj.color = (0.69, 0.73, 0.74, 1.0)
        else:
            box((board + side * 0.025, 0, court.backboard_bottom + h), (0.025, court.backboard_width / 2.0, h), (0.69, 0.73, 0.74))
        ring((bx, 0, court.rim_height), court.rim_radius + court.rim_tube, red, court.rim_tube)


class Mannequin:
    """Ellipsoids connect the sampled joint centers. No IK or pose filtering is applied."""

    def __init__(self, main):
        if main:
            body, mid, dark, accent = (0.03, 0.37, 0.44), (0.08, 0.55, 0.58), (0.012, 0.10, 0.17), (0.85, 0.96, 0.97)
        else:
            body, mid, dark, accent = (0.22, 0.26, 0.42), (0.32, 0.39, 0.55), (0.08, 0.10, 0.17), (0.52, 0.60, 0.74)
        colors = dict(
            chest=body, core=mid, hips=body, head=accent, nose=dark, neck=dark, shoulders=body, pelvis=body, shadow=(0.27, 0.28, 0.27)
        )
        limb = dict(
            arm=body,
            forearm=mid,
            palm=accent,
            elbow=dark,
            wrist=dark,
            shoulder=mid,
            thigh=body,
            calf=mid,
            knee=dark,
            ankle=dark,
            foot=accent,
            shoe=dark,
            toe=dark,
            shade=(0.2, 0.22, 0.22),
        )
        colors.update({side + name: color for side in ("l_", "r_") for name, color in limb.items()})
        self.parts = {name: sphere(color) for name, color in colors.items()}

    def animate(self, joints, frame):
        from mathutils import Vector

        def pose(name, position, scale, axis=None):
            obj = self.parts[name]
            obj.location, obj.scale = position, scale
            if axis is not None:
                obj.rotation_mode = "QUATERNION"
                obj.rotation_quaternion = Vector(axis).to_track_quat("Z", "Y")
                obj.keyframe_insert("rotation_quaternion", frame=frame)
            obj.keyframe_insert("location", frame=frame)
            obj.keyframe_insert("scale", frame=frame)

        def rod(name, a, b, radius, pad=0.04):
            pose(name, (a + b) / 2, (radius, radius, 0.5 * np.linalg.norm(a - b) + pad), b - a)

        j = {name: joints[idx] for name, idx in J.items()}
        v = j["chest"] - j["pelvis"]
        pose("shadow", np.r_[j["pelvis"][:2], 0.012], [0.41, 0.23, 0.006])
        pose("head", j["head"], [0.099, 0.099, 0.136], j["head_top"] - j["head"])
        rod("nose", 0.5 * (j["nose"] + j["head"]), j["nose"], 0.029, 0.009)
        rod("neck", j["chest"], j["head"], 0.069)
        rod("shoulders", j["l_shoulder"], j["r_shoulder"], 0.103)
        rod("pelvis", j["l_hip"], j["r_hip"], 0.112, 0.059)
        rod("hips", j["pelvis"], j["spine"], 0.14, 0.084)
        rod("core", j["spine"] - 0.13 * v, j["spine"] + 0.26 * v, 0.131, 0.062)
        rod("chest", j["spine"] + 0.06 * v, j["chest"] + 0.04 * v, 0.165, 0.095)
        for s in ("l_", "r_"):
            rod(s + "arm", j[s + "shoulder"], j[s + "elbow"], 0.064, 0.034)
            rod(s + "forearm", j[s + "elbow"], j[s + "wrist"], 0.055, 0.019)
            rod(s + "palm", j[s + "wrist"], j[s + "hand"], 0.047, 0.03)
            rod(s + "thigh", j[s + "hip"], j[s + "knee"], 0.089, 0.048)
            rod(s + "calf", j[s + "knee"], j[s + "ankle"], 0.07, 0.014)
            for label, r in (("elbow", 0.049), ("shoulder", 0.077), ("wrist", 0.035), ("knee", 0.068), ("ankle", 0.046)):
                pose(s + label, j[s + label], (r,) * 3)
            heel, toe = j[s + "heel"], j[s + "toe"]
            up = np.array([0, 0, 0.049])
            mid = (heel + toe) / 2.0
            rod(s + "foot", j[s + "ankle"], mid + up * 0.6, 0.054, 0.065)
            rod(s + "shoe", heel + up, toe + up, 0.052, 0.035)
            pose(s + "toe", toe + up, [0.038, 0.038, 0.037])
            pose(s + "shade", np.r_[mid[:2], 0.017], [0.135, 0.075, 0.006])


def render(data, court, fps, view, frames):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.render_aa = "FXAA"
    shading = scene.display.shading
    shading.light, shading.color_type = "STUDIO", "OBJECT"
    shading.show_specular_highlight = True
    shading.show_cavity = shading.show_shadows = False
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = _WIDTH, _HEIGHT
    scene.render.resolution_percentage = 100
    scene.frame_start, scene.frame_end = 1, len(data["joints"])
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 94
    scene.render.filepath = str(frames / "f")
    scene.world = bpy.data.worlds.new("Backdrop")
    scene.world.color = (0.20, 0.25, 0.31)

    targets, offset, width = camera(data, court, view, fps)
    bpy.ops.object.camera_add()
    cam = scene.camera = bpy.context.object
    cam.rotation_euler = Vector(-offset).to_track_quat("-Z", "Y").to_euler()
    if width:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = width
    else:
        cam.data.lens = 42

    floor(court)
    ball = sphere((0.98, 0.19, 0.027))
    ball.scale = (court.ball_radius,) * 3
    ball.rotation_mode = "QUATERNION"
    shadow = sphere((0.35, 0.33, 0.30))
    shadow.scale = (0.12, 0.09, 0.006)
    for rot in [(0, 0, 0), (math.pi / 2, 0, 0), (0, math.pi / 2, 0)]:
        seam = ring((0, 0, 0), 1.0, (0.11, 0.03, 0.02), 0.028)
        seam.parent = ball
        seam.rotation_euler = rot
    players = [Mannequin(i == 0) for i in range(data["joints"].shape[1])]
    for i, target in enumerate(targets):
        for player, joints in zip(players, data["joints"][i]):
            player.animate(joints, i + 1)
        ball.location = data["ball_pos"][i]
        ball.rotation_quaternion = data["ball_quat"][i]
        shadow.location = (*data["ball_pos"][i, :2], 0.011)
        cam.location = target + offset
        for obj in (cam, ball, shadow):
            obj.keyframe_insert("location", frame=i + 1)
        ball.keyframe_insert("rotation_quaternion", frame=i + 1)
    if "FINISHED" not in bpy.ops.render.render(animation=True):
        raise RuntimeError("Blender cancelled the preview")


def main(argv=None):
    args = parser().parse_args(argv)
    if args.out.suffix.lower() != ".mp4":
        raise ValueError("Output must be an .mp4 file")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install FFmpeg to encode the preview")
    data, court, fps = load_motion(args)
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".preview-", dir=output.parent) as temp:
        frames = Path(temp)
        render(data, court, fps, args.view, frames)
        # A gap in a numbered sequence makes FFmpeg silently encode a prefix.
        for i in range(1, len(data["joints"]) + 1):
            path = frames / f"f{i:04d}.jpg"
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Missing preview frame {i}")
        movie = frames / "preview.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-framerate",
                str(fps),
                "-start_number",
                "1",
                "-i",
                str(frames / "f%04d.jpg"),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            check=True,
        )
        movie.replace(output)
    print(f"{output}   {len(data['joints'])} frames at {fps:g} fps")


if __name__ == "__main__":
    main()
