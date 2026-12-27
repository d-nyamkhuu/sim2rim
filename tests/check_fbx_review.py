"""Create a synthetic Bip001 armature and exercise the local FBX inspectors in separate bpy processes."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy


def create(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 25
    scene.render.fps = 24
    bpy.ops.object.armature_add(enter_editmode=True)
    arm = bpy.context.object
    bones = arm.data.edit_bones
    root = bones[0]
    root.name = "Bip001 Pelvis"
    root.head = (0, 0, 1)
    root.tail = (0, 0, 1.2)
    for name, position in [("Head", (0, 0, 1.7))] + [
        (f"{side} {part}", (x, 0, z))
        for side, x in (("L", 0.15), ("R", -0.15))
        for part, z in (("Thigh", 1), ("Calf", 0.5), ("Foot", 0.1), ("Hand", 1.1), ("Forearm", 1.3))
    ]:
        bone = bones.new("Bip001 " + name)
        bone.parent = root
        bone.head = position
        bone.tail = (*position[:2], position[2] + 0.1)
    bpy.ops.object.mode_set(mode="POSE")
    pelvis = arm.pose.bones["Bip001 Pelvis"]
    for frame, x in ((1, 0), (25, 1)):
        pelvis.location.x = x
        pelvis.keyframe_insert("location", frame=frame)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.export_scene.fbx(filepath=str(path), add_leaf_bones=False, bake_anim_simplify_factor=0)


def main():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "walk.fbx"
        create(path)

        def run(name):
            return subprocess.check_output([sys.executable, f"tools/realism/{name}.py", tmp], text=True)

        raw = run("probe_fbx").split("PROBE_JSON_BEGIN")[1].split("PROBE_JSON_END")[0]
        entry = json.loads(raw)[path.name]
        assert entry["ok"] and entry["bones"] == 12 and entry["actions"][0]["fcurves"] > 0, entry
        motion = json.loads(run("loco_probe").split("LOCO_JSON ")[1].splitlines()[0])[path.name]
        assert motion["ok"] and motion["travel"] == 1 and motion["loop_err_m"] == 0, motion
        print(motion)


if __name__ == "__main__":
    main()
