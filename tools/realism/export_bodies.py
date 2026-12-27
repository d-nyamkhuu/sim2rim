"""Export evaluated production body meshes and armature landmarks at zero-based clip frames."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

GROUPS = ("pelvis", "spine_01", "spine_02", "spine_03", "thigh_l", "thigh_r")


def vertices(mesh, field):
    values = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get(field, values)
    return values.reshape(-1, 3)


def body_rest(body, arm):
    rest = vertices(body.data, "co")
    weights = np.zeros((len(rest), len(GROUPS)), np.float32)
    dominant = np.full(len(rest), -1)
    indices = {g.index: GROUPS.index(g.name) for g in body.vertex_groups if g.name in GROUPS}
    for v in body.data.vertices:
        best = 0
        for g in v.groups:
            if g.group in indices:
                weights[v.index, indices[g.group]] = g.weight
            if g.weight > best:
                dominant[v.index], best = g.group, g.weight
    return {
        "name": np.array(body.name),
        "rest": rest,
        "w": weights,
        "dom": dominant,
        "bones": np.array([g.name for g in body.vertex_groups]),
        "posebones": np.array([b.name for b in arm.pose.bones]),
    }


def body_pose(body, arm, f, rest):
    mesh = body.data
    if len(mesh.vertices) != len(rest["rest"]):
        raise ValueError("Body modifier changed the vertex count")
    world = np.array(body.matrix_world)
    points = vertices(mesh, "co") @ world[:3, :3].T + world[:3, 3]
    normals = vertices(mesh, "normal") @ np.linalg.inv(world[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    rig = np.array(arm.matrix_world)
    bones = [arm.pose.bones[str(name)] for name in rest["posebones"]]
    endpoints = np.array([[pb.head[:], pb.tail[:]] for pb in bones])
    return {
        f"f{f}": points,
        f"n{f}": normals.astype(np.float32),
        f"bonepos_f{f}": endpoints @ rig[:3, :3].T + rig[:3, 3],
        f"bonemat_f{f}": np.array([np.array(pb.matrix)[:3, :3] for pb in bones]),
    }


def export(clip, output, frames, pids=None, *, bones=False):
    """Evaluate the whole animation before sampling. Preserve the original player IDs on subsets."""
    import bpy

    from sim2rim.render.blender_main import RenderContext, build_people

    if bones:
        from tools.realism.export_bones import bone_pose as pose
        from tools.realism.export_bones import bone_rest as bind
    else:
        pose, bind = body_pose, body_rest

    if output.suffix != ".npz" or output.exists():
        raise ValueError(f"Choose a new .npz file for export, got {output}")
    ctx = RenderContext.from_dir(str(clip), stage="rgb")
    try:
        if not frames or sorted(set(frames)) != frames or frames[0] < 0 or frames[-1] >= ctx.n_frames:
            raise ValueError(f"Supply increasing frame indices from 0 to {ctx.n_frames - 1}")
        people = ctx.cfg["people"]
        if pids is not None:
            indices = [i for i, p in enumerate(people) if p["pid"] in pids]
            if not indices or len(indices) != len(pids):
                raise ValueError("Requested players must be distinct and present in the clip")
            ctx.cfg["people"] = [people[i] for i in indices]
            # build_people reads only these tracks. Pose each rig over the full timeline.
            data = {k: ctx.gt[k] for k in ("ball_pos", "cut", "ball_holder") if k in ctx.gt}
            data["joints"] = ctx.gt["joints"][:, indices]
            ctx.close()
            ctx.gt = data

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.frame_end = ctx.n_frames
        scene.render.fps = round(ctx.cfg["fps"])
        scene.render.fps_base = scene.render.fps / ctx.cfg["fps"]
        col = bpy.data.collections.new("people")
        scene.collection.children.link(col)
        rigs = {}
        for person in build_people(ctx, col):
            body = person["objs"][0]
            arm = body.find_armature()
            if arm is None:
                raise ValueError(f"No armature found for {body.name}")
            rigs[person["pid"]] = body, arm, bind(body, arm)
        result = {
            "frames": np.asarray(frames),
            "pids": np.asarray(list(rigs)),
            "n_frames": ctx.n_frames,
            "world_input_key": ctx.cfg.get("world_input_key", ""),
            "ball_radius": ctx.court.ball_radius,
        }
        if not bones:
            result["groups"] = np.array(GROUPS)
        for pid, (_, _, rest) in rigs.items():
            result.update({f"p{pid}_{k}": v for k, v in rest.items()})
        for frame in frames:
            scene.frame_set(frame + 1)
            graph = bpy.context.evaluated_depsgraph_get()
            for pid, (body, arm, rest) in rigs.items():
                data = pose(body.evaluated_get(graph), arm.evaluated_get(graph), frame, rest)
                result.update({f"p{pid}_{k}": v for k, v in data.items()})
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as archive:
            np.savez_compressed(archive, **result)
        print(f"Blender {bpy.app.version_string} exported {len(rigs)} rigs at {len(frames)} frames to {output}")
    finally:
        ctx.close()


def main(*, bones=False):
    parser = argparse.ArgumentParser(description="Sample production armatures" if bones else __doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("frames", type=int, nargs="+")
    parser.add_argument("--pids", type=int, nargs="+")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None)
    export(args.clip, args.output, args.frames, args.pids, bones=bones)


if __name__ == "__main__":
    main()
