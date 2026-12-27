"""Inspect the contents and root motion of local FBX files in a fresh Blender process."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def load(path):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    status = bpy.ops.import_scene.fbx(filepath=str(path.resolve()), use_anim=True)
    if "FINISHED" not in status:
        raise ValueError(f"FBX import failed for {path}")
    return next((obj for obj in bpy.data.objects if obj.type == "ARMATURE"), None)


def frame_range(arm):
    animation = arm.animation_data
    if animation and animation.action:
        return tuple(round(t) for t in animation.action.frame_range)
    raise ValueError(f"No active action on {arm.name}")


def describe(arm):
    import bpy

    scene = bpy.context.scene
    data = bpy.data
    actions = []
    for action in data.actions:
        if hasattr(action, "fcurves"):
            count = len(action.fcurves)
        else:
            count = sum(len(bag.fcurves) for layer in action.layers for strip in layer.strips for bag in strip.channelbags)
        actions.append(dict(name=action.name, frames=list(action.frame_range), fcurves=count))
    info = dict(
        objects=dict(Counter(obj.type for obj in data.objects)),
        verts=sum(len(obj.data.vertices) for obj in data.objects if obj.type == "MESH"),
        materials=[m.name for m in data.materials][:8],
        images=[image.name for image in data.images][:8],
        actions=actions,
        fps=scene.render.fps / scene.render.fps_base,
    )
    if arm is not None:
        names = [bone.name for bone in arm.data.bones]
        roots = [bone.name for bone in arm.data.bones if bone.parent is None]
        info.update(armature=arm.name, bones=len(names), bone_sample=names[:12], root_bones=roots)
        if roots and arm.animation_data and arm.animation_data.action:
            for label, frame in zip(("start", "end"), frame_range(arm)):
                scene.frame_set(frame)
                point = arm.matrix_world @ arm.pose.bones[roots[0]].head
                info["root_world_" + label] = [round(x, 3) for x in point]
    return info


def inspect_directory(description, analyze, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("directory", type=Path)
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    files = sorted(p for p in args.directory.iterdir() if p.is_file() and p.suffix.lower() == ".fbx")
    if not files:
        parser.error("No FBX files found")
    result = {}
    for path in files:
        try:
            result[path.name] = dict(file=path.name, ok=True, **analyze(load(path)))
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            result[path.name] = dict(file=path.name, ok=False, error=str(exc))
    return result


if __name__ == "__main__":
    result = inspect_directory(__doc__, describe)
    print("PROBE_JSON_BEGIN")
    print(json.dumps(result, indent=1))
    print("PROBE_JSON_END")
