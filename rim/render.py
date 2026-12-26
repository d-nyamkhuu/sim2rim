"""Render a replay with Blender 5 (bpy) and FFmpeg.

python -m rim.render play.npz side.mp4 --device gpu --view side
python -m rim.render play.npz frame.png --start 24 --preset final
"""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from .timeline import Replay
from .dimensions import COURTS
from .skin import skin
from .camera import camera_track, VIEWS, ZERO
from .timeline import HZ

PRESETS = {
    "quick": (640, 360, 3),
    "preview": (960, 540, 6),
    "hd": (1280, 720, 12),
    "final": (1920, 1080, 32),
}


def ball_rotations(replay):
    """Cosmetic backspin integrated on the replay clock, frozen under a hand."""
    rotations = np.repeat(np.eye(3)[None], len(replay), axis=0)
    cuts = set(replay.meta.get("cuts", []))
    for i, travel in enumerate(np.diff(replay.ball, axis=0), 1):
        if i in cuts:
            continue
        rotations[i] = rotations[i - 1]
        speed = np.linalg.norm(travel[:2])
        if speed < 1e-7 or replay.hands[i - 1].any():
            continue
        x, y = travel[1] / speed, -travel[0] / speed
        cross = np.array([[0.0, 0.0, y], [0.0, 0.0, -x], [-y, x, 0.0]])
        angle = 6.0 / HZ
        delta = (
            np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
        )
        rotations[i] = delta @ rotations[i - 1]
    return rotations


def configure(scene, preset, device):
    import bpy

    scene.render.engine = "CYCLES"
    if device == "gpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
            try:
                prefs.compute_device_type = backend
                prefs.refresh_devices()
            except (TypeError, ValueError):
                continue
            for d in prefs.devices:
                d.use = d.type == backend
            selected = [d.name for d in prefs.devices if d.use]
            if selected:
                print(f"Cycles {backend} {selected}", flush=True)
                break
        else:
            raise RuntimeError("No supported Cycles GPU detected")
        scene.cycles.device = "GPU"
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_use_gpu = True
    else:
        scene.cycles.device = "CPU"
    width, height, spp = PRESETS[preset]
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 12
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.sample_clamp_indirect = 3
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Night")
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.16,
        0.20,
        0.28,
        1.0,
    )


def player(actor, joints):
    from .court import material, geometry

    team = actor["team"] % 2
    colors = {
        "skin": ("a36141", "814631", "c88658", "935135")[actor["id"] % 4],
        "hair": "201617",
        "lip": "63372c",
        "ink": "142342",
        "sock": "f9f7f1",
        "shoe": ("f5fafa", "1d294c")[team],
        "kit": ("f9f7ef", "c32349")[team],
        "number": ("182d53", "fff8f2")[team],
        "stripe": ("198aaa", "f4aa47")[team],
    }
    if actor["team"] < 0 or actor["role"] in ("referee", "official"):
        colors.update(kit="333d49", number="e1e4e7", stripe="999fa7", shoe="1c2230")
    mesh = skin(joints, actor)
    mats = [material(key, value) for key, value in colors.items()]
    indexes = {key: i for i, key in enumerate(colors)}
    return geometry(
        f"Player {actor['id']}",
        mesh.vertices(),
        mesh.faces,
        mats,
        [indexes[key] for key in mesh.materials],
        True,
    )


def render(args):
    replay = Replay.load(args.input)
    samples = replay.sample(args.fps)
    width, height, _ = PRESETS[args.preset]
    target = camera_track(
        replay,
        args.fps,
        args.view,
        width,
        height,
        distortion=args.distortion,
        samples=samples,
    )
    rotations = ball_rotations(replay)
    still = args.output.suffix.lower() == ".png"
    count = (
        1
        if still
        else (args.frames if args.frames is not None else len(target) - args.start)
    )
    if count < 1 or args.start < 0 or args.start + count > len(target):
        raise ValueError(f"Requested frames outside replay of {len(target)} frames")
    if args.output.suffix.lower() not in (".png", ".mp4"):
        raise ValueError("Output must end in .png or .mp4")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import bpy
    from mathutils import Matrix
    from . import court

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure(scene, args.preset, args.device)
    surrounds = court.build(COURTS[replay.meta.get("court", "nba")])
    ball = court.ball()
    meshes = [
        player(a, j).data for a, j in zip(replay.actors, samples["joints"][args.start])
    ]
    camera = court.link("Camera", bpy.data.cameras.new("Game"))
    scene.camera = camera
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = 36.0
    ball.rotation_mode = "QUATERNION"
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        tmp = Path(tmp)
        for k in range(count):
            frame = args.start + k
            calibration = target[frame]
            camera.data.lens = calibration.lens
            camera.matrix_world = Matrix(calibration.blender_matrix.tolist())
            # Hide the near wall and seating from camera rays only.
            for item, direction in surrounds:
                item.visible_camera = bool(direction @ calibration.rotation[2] >= -1e-6)
            ball.location = samples["ball"][frame]
            tick = min(len(replay) - 1, int(frame * HZ / args.fps))
            ball.rotation_quaternion = Matrix(rotations[tick].tolist()).to_quaternion()
            for a, mesh, j in zip(replay.actors, meshes, samples["joints"][frame]):
                vertices = skin(j, a, False, ball=samples["ball"][frame]).vertices()
                mesh.vertices.foreach_set("co", vertices.ravel())
                mesh.update()
            scene.render.filepath = str((tmp / f"{k:05d}.png").resolve())
            bpy.ops.render.render(write_still=True)
            if any(calibration.distortion):
                from PIL import Image

                with Image.open(scene.render.filepath) as image:
                    distorted = calibration.distort_image(np.asarray(image))
                Image.fromarray(distorted).save(scene.render.filepath)
        if still:
            os.replace(tmp / "00000.png", args.output)
        else:
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-framerate",
                    str(args.fps),
                    "-i",
                    str(tmp / "%05d.png"),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    "-vf",
                    "scale=out_color_matrix=bt709:out_range=tv",
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(tmp / "clip.mp4"),
                ],
                check=True,
            )
            os.replace(tmp / "clip.mp4", args.output)


def configure_parser(parser):
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--view", choices=VIEWS, default="side")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--preset", choices=PRESETS, default="preview")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--start", type=int, default=0, help="First output frame (zero based)"
    )
    parser.add_argument("--frames", type=int)
    parser.add_argument(
        "--distortion",
        nargs=5,
        type=float,
        default=ZERO,
        metavar=("K1", "K2", "P1", "P2", "K3"),
    )
    parser.set_defaults(run=render)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    render(parser.parse_args())


if __name__ == "__main__":
    main()
