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
from .skin import skin, unit

PRESETS = {
    "quick": (640, 360, 3),
    "preview": (960, 540, 6),
    "hd": (1280, 720, 12),
    "final": (1920, 1080, 32),
}


def camera_track(replay, samples, fps, view):
    """Smoothly follow the ball, retaining feet and clearance for shot arcs."""
    close = view == "side"
    direction = unit(
        np.array([0.48, -1.0, 0.23]) if close else np.array([-0.28, -1.0, 0.63])
    )
    ball = samples["ball"].astype(float)
    center = ball.copy()
    if not close:
        center[:, 0] = np.clip(center[:, 0], -8.7, 8.7)
        center[:, 1] = np.clip(center[:, 1] * 0.58, -2.4, 2.4)
    else:
        center[:, 0] = np.clip(center[:, 0], -13.6, 13.6)
        center[:, 1] *= 0.89
    center[:, 2] = np.maximum(1.48, 0.48 * ball[:, 2]) if close else 1.30
    duration = 0.37 if close else 0.60
    half = max(1, round(fps * duration))
    window = np.hanning(2 * half + 1)

    def smooth(rows):
        return np.stack(
            [
                np.convolve(
                    np.pad(row, half, mode="edge"), window / window.sum(), "valid"
                )
                for row in rows.T
            ],
            axis=-1,
        )

    width = max(7.25, np.max(ball[:, 2]) * 2.1 + 1.0) if close else 18.8
    cuts = sorted(
        {int(np.ceil(tick * fps / 120)) for tick in replay.meta.get("cuts", [])}
    )
    for start, end in zip([0, *cuts], [*cuts, len(center)]):
        if start < end:
            center[start:end] = smooth(center[start:end])
    return center, direction, float(width)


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
    scene.world.color = (0.16, 0.20, 0.28)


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
    target, offset, width = camera_track(replay, samples, args.fps, args.view)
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
    from mathutils import Vector
    from . import court

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure(scene, args.preset, args.device)
    court.build(COURTS[replay.meta.get("court", "nba")])
    ball = court.ball()
    meshes = [
        player(a, j).data for a, j in zip(replay.actors, samples["joints"][args.start])
    ]
    camera = court.link("Camera", bpy.data.cameras.new("Game"))
    scene.camera = camera
    camera.data.lens = 56
    camera.rotation_euler = Vector(-offset).to_track_quat("-Z", "Y").to_euler()
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        tmp = Path(tmp)
        for k in range(count):
            frame = args.start + k
            camera.location = target[frame] + offset * (width * camera.data.lens / 36)
            ball.location = samples["ball"][frame]
            ball.rotation_euler = (0.33, samples["time"][frame] * 6.0, 0.52)
            for a, mesh, j in zip(replay.actors, meshes, samples["joints"][frame]):
                vertices = skin(j, a, False).vertices()
                mesh.vertices.foreach_set("co", vertices.ravel())
                mesh.update()
            scene.render.filepath = str((tmp / f"{k:05d}.png").resolve())
            bpy.ops.render.render(write_still=True)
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
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(tmp / "clip.mp4"),
                ],
                check=True,
            )
            os.replace(tmp / "clip.mp4", args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--view", choices=("side", "broadcast"), default="side")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--preset", choices=PRESETS, default="preview")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--start", type=int, default=0, help="First output frame (zero based)"
    )
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()
    render(args)


if __name__ == "__main__":
    main()
