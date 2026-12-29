"""Run the 38 additional motion screens on a recorded player using Blender.

From the repository root, with dependencies installed in .venv, run

    blender -b --factory-startup --python-exit-code 1 -P tools/realism/audit_clip.py \
        -- gt.npz assets/humans/MODEL.npz --player 0 --output out/clip_review

Accepts a replay.npz at native tick rate or a gt.npz with frame-indexed events. The
isolated action library uses placeholder ball coordinates when unheld,
so use --isolated for such input. Use an empty output directory.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project))
    for pattern in (".venv/lib/python*/site-packages", ".venv/Lib/site-packages"):
        sys.path.extend(map(str, project.glob(pattern)))

import numpy as np

from sim2rim.core.court import get_court
from sim2rim.core.skeleton import J
from sim2rim.render import rig_pose as rp
from tools.realism import audit_surfaces, pose_audit
from tools.realism.audit_report import classify


def load_rig(data, height):
    """Reconstruct rest axes from the exported heads, tails and bone rolls."""
    scale = height / float(data["height"])
    heads, tails = data["bone_heads"] * scale, data["bone_tails"] * scale
    names = list(map(str, data["bone_names"]))
    mesh = data["verts"] * scale, names, data["w_bone"], data["w_vert"], data["w_val"]
    axis = rp.normalized(tails - heads)
    basis = rp.axis_rotation(axis, data["bone_rolls"]) @ rp.swing_between(
        np.tile([0.0, 1.0, 0.0], (len(axis), 1)), axis
    )
    bones = {
        n: SimpleNamespace(
            name=n, head_local=h, tail_local=e, length=np.linalg.norm(e - h), matrix_local=m
        )
        for n, h, e, m in zip(names, heads, tails, basis)
    }
    rest = {n: (b.matrix_local, b.head_local, b.length) for n, b in bones.items()}
    arm = SimpleNamespace(data=SimpleNamespace(bones=bones), pose=SimpleNamespace(bones=bones))
    return arm, rest, mesh


def hand_polygons(data, mesh, transforms):
    """Map complete polygons into the compact vertex order used by rig_pose.skin_hand."""
    vertices, names, bone, vertex, weight = mesh
    selected = np.isin(bone, [names.index(n) for n in transforms])
    keep = np.bincount(vertex[selected], weights=weight[selected], minlength=len(vertices)) > 0.5
    count, indices = data["face_counts"], data["face_verts"]
    mapped = (np.cumsum(keep) - 1)[indices]
    start = np.r_[0, np.cumsum(count)[:-1]]
    valid = np.minimum.reduceat(keep[indices], start)
    return [mapped[i : i + n].tolist() for i, n in zip(start[valid], count[valid])]


def _cache_key(record, model, player, court, isolated):
    """Only other players' skeletons and sizes can change on a cache hit."""
    import scipy
    import trimesh

    blender = getattr(sys.modules.get("bpy"), "app", None)
    versions = (
        sys.version,
        np.__version__,
        scipy.__version__,
        trimesh.__version__,
        getattr(blender, "build_hash", None),
    )
    digest = hashlib.sha256(repr((versions, player, court, isolated)).encode())
    root = Path(__file__).resolve().parents[2]
    # Err on the side of a miss when solver code or geometry changes.
    sources = sorted((root / "sim2rim").rglob("*.py"))
    for path in [
        Path(model),
        Path(__file__),
        Path(pose_audit.__file__),
        Path(audit_surfaces.__file__),
        *sources,
    ]:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    arrays = [record[k] for k in ("ball_pos", "ball_holder", "events", "cut", "fps")]
    arrays.extend([record["joints"][:, player], record["action"][:, player], record["height"][player]])
    for value in arrays:
        array = np.asarray(value)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def measure_player(record, model, player, court, isolated=False, *, cache=None):
    if cache is None:
        return _measure_player(record, model, player, court, isolated)

    key = _cache_key(record, model, player, court, isolated)
    path = Path(cache) / (key + ".npz")
    if path.exists():
        with np.load(path) as saved:
            x, shape = saved["x"], (saved["points"], saved["radii"])
    else:
        x, shape = _measure_player(record, model, player, court, isolated, return_shape=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent workers must never see a partially written archive.
        with TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / path.name
            np.savez_compressed(tmp, x=x, points=shape[0], radii=shape[1])
            tmp.replace(path)
    if not isolated:
        height = float(record["height"][player])
        x[:, 0, list(pose_audit.RULES).index("player_contact")] = pose_audit._other_players(
            shape, height, record["joints"], record["height"], player
        )
    return x


def _measure_player(record, model, player, court, isolated, *, return_shape=False):
    height = float(record["height"][player])
    joints = record["joints"][:, player].astype(float)
    ball, holder = record["ball_pos"], record["ball_holder"]
    fps = float(record["fps"])
    cuts = record["cut"].astype(bool)
    held = holder == player
    events = [
        e
        for e in json.loads(str(record["events"]))
        if e.get("player") == player and e["type"] in rp.HAND_EVENTS
    ]
    hands, faces = {}, {}
    with np.load(model) as data:
        arm, rest, mesh = load_rig(data, height)
        bones = arm.data.bones
        sol = rp.solve_pose(rest, joints, J)
        curves = rp._pose_hands(
            arm, sol, rest, joints, J, ball, events, fps, cuts, court.ball_radius, mesh, held, height
        )
        rp.clear_hand_rims(sol, rest, bones, curves, mesh, court, ball, cuts, fps)
        for side in "lr":
            rotation, wrist, _ = sol["hand_" + side]
            transforms = rp.hand_transforms(rotation, rest, side, bones, curves, np.arange(len(ball)))
            skin = rp.skin_hand(mesh, transforms) + wrist[:, None]
            faces[side] = hand_polygons(data, mesh, transforms)
            # The shared sweep interface expects legacy columns 4, 7 and 8.
            metrics = np.zeros((len(ball), 9))
            metrics[2:, 4] = np.linalg.norm(np.diff(wrist, n=2, axis=0), axis=1) * fps
            relative = skin - ball[:, None]
            minimum = np.sqrt(pose_audit.dot(relative, relative).min(1))
            metrics[:, 7] = 1000 * (minimum - court.ball_radius)
            metrics[:, 8] = held & (np.linalg.norm(joints[:, J[side + "_hand"]] - ball, axis=1) < 0.18)
            hands[side] = metrics, skin, transforms
    surfaces = audit_surfaces.prepare(model)
    shoes = audit_surfaces.seat_shoes(surfaces, height, sol, rest, joints, cuts=cuts, fps=fps)
    cloth = audit_surfaces.uniform_hits(surfaces, height, sol, rest, hands, faces)
    subframes = {
        s: pose_audit.interpolated_depths(sol, rest, bones, curves, mesh, court, ball, cuts, height, s)
        for s in "lr"
    }
    return pose_audit.measure(
        sol,
        rest,
        bones,
        hands,
        shoes,
        cloth,
        joints=joints,
        ball=ball,
        live=holder >= 0 if isolated else np.ones(len(holder), bool),
        actions=record["action"][:, player],
        holder=holder,
        cuts=cuts,
        fps=fps,
        height=height,
        court=court,
        subframes=subframes,
        return_shape=return_shape,
        roster=None if isolated or return_shape else (record["joints"], record["height"], player),
    )


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--player", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, help="Reuse posed geometry across audits of the same player"
    )
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--court", choices=["nba", "wnba", "ncaa", "fiba"])
    args = parser.parse_args(argv)
    root = args.output
    if root.exists() and any(root.iterdir()):
        parser.error("Use an empty output directory")
    replay_id = None
    with np.load(args.recording, allow_pickle=False) as archive:
        if "metadata" in archive and "fps" not in archive:
            from sim2rim.replay_diagnostics import audit_inputs
            from sim2rim.sim.replay import Replay

            replay = Replay.load(args.recording)
            record, replay_id = audit_inputs(replay)
            court = replay.court
        else:
            scene = args.recording.with_name("scene.json")
            meta = json.loads(scene.read_text(encoding="utf-8")) if scene.is_file() else {}
            court = get_court(
                args.court or meta.get("court", "nba"), meta.get("hoop", {}).get("board_shape", "rect")
            )
            record = {k: archive[k] for k in ("ball_pos", "ball_holder", "joints", "cut")}
            if "fps" in archive:
                record.update({k: archive[k] for k in ("height", "action", "events", "fps")})
            else:
                # Production clips keep semantic labels in the sibling scene.
                record.update(
                    height=np.array([actor["height"] for actor in meta["people_meta"]]),
                    action=np.asarray(meta["action_labels"]),
                    events=json.dumps(meta["events"]),
                    fps=meta["fps"],
                )
    if not 0 <= args.player < len(record["height"]):
        parser.error("Invalid player index")
    x = measure_player(record, args.model, args.player, court, args.isolated, cache=args.cache)
    track = {
        "kind": "movement" if args.isolated else "recording",
        "name": args.recording.stem,
        "player": args.player,
        "frames": len(x),
        "labels": list(map(str, record["action"][:, args.player])),
    }
    if replay_id:
        track["replay_id"] = replay_id
    (root / "measures").mkdir(parents=True)
    (root / "cases.json").write_text(json.dumps([track]), encoding="utf-8")
    (root / "models.txt").write_text(args.model.stem + "\n", encoding="utf-8")
    np.savez_compressed(
        root / "measures" / "0.npz", model=args.model.stem, keys=list(pose_audit.RULES), x=x
    )
    classify(root, partial=False, cuda=False)


if __name__ == "__main__":
    # In the pip build, importing bpy first registers Blender's mathutils modules.
    import bpy  # noqa: F401

    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:])
