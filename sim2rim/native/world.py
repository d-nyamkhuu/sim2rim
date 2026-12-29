"""Build synchronized, JSON-compatible master records from a committed replay."""

import json
from fractions import Fraction
from math import ceil

import numpy as np

from ..engine.dimensions import recorded_court
from ..engine.timeline import HZ, JOINTS, Replay
from .camera import VIEWS, ZERO, Camera, camera_track
from .raster import Raster, ball_mesh, basket_mesh, triangulate
from .skin import skin

FORMAT = "rim.labels/1"
# Interior skeletal landmarks sit behind the corresponding outer skin.
_ALLOWANCE = np.array(
    [
        0.23,
        0.22,
        0.23,
        0.11,
        0.15,
        0.05,
        0.027,
        0.021,
        0.021,
        0.024,
        0.024,
        0.14,
        0.14,
        0.082,
        0.082,
        0.061,
        0.061,
        0.064,
        0.064,
        0.17,
        0.17,
        0.098,
        0.098,
        0.092,
        0.092,
        0.07,
        0.07,
        0.07,
        0.07,
    ]
)


def _plain(value):
    return json.loads(json.dumps(value, allow_nan=False, default=np.generic.item))


def annotate(
    replay: Replay,
    views=("broadcast",),
    fps=30,
    width=960,
    height=540,
    *,
    masks=False,
    distortion=ZERO,
):
    """Sample once, evaluate each skin once per frame, project to every view.

    Return {view_name: master}. Frame indices are zero based. Player and ball
    bounding boxes enclose visible pixels, with [0, 0, 0, 0] for empty regions.
    """
    replay.validate()
    views = (views,) if isinstance(views, str) else tuple(views)
    if not views or len(set(views)) != len(views):
        raise ValueError("Expected one or more distinct views")
    samples = replay.sample(fps)
    tracks = {
        name: camera_track(replay, fps, name, width, height, distortion=distortion, samples=samples)
        for name in views
    }
    dimensions = recorded_court(replay.meta)
    court = dimensions.landmarks()
    hardware = basket_mesh(dimensions)
    locations = np.array(list(court.values()))
    records = {
        name: _plain(
            {
                "format": FORMAT,
                "view": name,
                "width": width,
                "height": height,
                "fps": fps,
                "ticks": len(replay),
                "meta": replay.meta,
                "masks": masks,
                "actors": replay.actors,
                "events": samples["events"],
                "joints": JOINTS,
                "court": court,
                "frames": [],
            }
        )
        for name in views
    }
    faces = {}
    sphere, sphere_faces = ball_mesh(dimensions.ball_radius)
    ball_id = len(replay.actors)
    for frame, time in enumerate(samples["time"]):
        ball = samples["ball"][frame]
        geometry = []
        for i, actor in enumerate(replay.actors):
            joints = samples["joints"][frame, i]
            mesh = skin(joints, actor, build=i not in faces, ball=ball, ball_radius=dimensions.ball_radius)
            if i not in faces:
                faces[i] = triangulate(mesh.faces)
            geometry.append((mesh.vertices(), mesh.landmarks))

        for name, master in records.items():
            camera = tracks[name][frame]
            raster = Raster(camera)
            raster.draw(-2, *hardware)
            for i, (vertices, _) in enumerate(geometry):
                raster.draw(i, vertices, faces[i])
            raster.draw(ball_id, sphere + ball, sphere_faces)
            players = []
            for i, (_, xyz) in enumerate(geometry):
                size = replay.actors[i]["height"] / 1.94
                players.append(
                    dict(
                        id=i,
                        xyz=xyz.tolist(),
                        simulation_xyz=samples["joints"][frame, i].tolist(),
                        feet=samples["feet"][frame, i].tolist(),
                        hands=samples["hands"][frame, i].tolist(),
                        keypoints=raster.keypoints(xyz, i, _ALLOWANCE * size),
                        **raster.region(i, masks),
                    )
                )
            master["frames"].append(
                {
                    "frame": frame,
                    "time": float(time),
                    "camera": camera.metadata(),
                    "players": players,
                    "ball": dict(
                        xyz=ball.tolist(),
                        owner=int(samples["owner"][frame]),
                        keypoints=raster.keypoints([ball], ball_id, 0.13),
                        **raster.region(ball_id, masks),
                    ),
                    "court": dict(zip(court, raster.keypoints(locations, -1, 0.0))),
                }
            )
    for master in records.values():
        validate(master)
    return records


def _check_points(camera, xyz, points, count):
    xyz, points = np.asarray(xyz, float), np.asarray(points, float)
    if xyz.shape != (count, 3) or points.shape != (count, 3):
        raise ValueError("Incorrect landmark count")
    uv, depth = camera.project(xyz)
    in_frame = (depth >= 0.1) & (uv >= 0).all(1) & (uv < (camera.width, camera.height)).all(1)
    if (
        not np.isin(points[:, 2], [0, 1, 2]).all()
        or not np.array_equal(in_frame, points[:, 2] != 0)
        or not np.allclose(uv, points[:, :2], rtol=1e-9, atol=1e-4)
    ):
        raise ValueError("Inconsistent landmark projection or visibility")


def _check_region(record, width, height, masks):
    x, y, w, h = record["bbox"]
    if (
        any(type(v) is not int or v < 0 for v in (x, y, w, h))
        or x + w > width
        or y + h > height
        or (not w or not h)
        and any((x, y, w, h))
    ):
        raise ValueError("Invalid bounding box")
    if masks or "mask" in record:
        rle = record["mask"]
        counts = rle["counts"]
        if (
            rle["size"] != [height, width]
            or not counts
            or any(type(v) is not int or v < 0 for v in counts)
            or sum(counts) != width * height
            or 0 in counts[1:]
        ):
            raise ValueError("Invalid mask runs")
        # Recover exact bounds without allocating the decoded image.
        ends = np.cumsum(counts)
        starts, stops = ends[:-1:2], ends[1::2] - 1
        expected = [0] * 4
        if starts.size:
            xmin, ymin = np.divmod(starts, height)
            xmax, ymax = np.divmod(stops, height)
            top, bottom = (0, height - 1) if np.any(xmin != xmax) else (ymin.min(), ymax.max())
            expected = [xmin[0], top, xmax[-1] + 1 - xmin[0], bottom + 1 - top]
        if expected != record["bbox"]:
            raise ValueError("Mask and box disagree")


def validate(master):
    """Reject broken calibrations, actor associations, event times and masks."""
    try:
        _validate(master)
    except (IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid master record ({exc})") from exc


def _validate(master):
    json.dumps(master, allow_nan=False)
    if master["format"] != FORMAT or master["joints"] != list(JOINTS):
        raise ValueError("Unsupported master record")
    fps, width, height = master["fps"], master["width"], master["height"]
    frames, actors = master["frames"], master["actors"]
    if any(type(v) is not int or v <= 0 for v in (width, height, master["ticks"])):
        raise ValueError("Invalid frame dimensions or tick count")
    if (
        master["view"] not in VIEWS
        or type(master["masks"]) is not bool
        or not isinstance(master["meta"], dict)
    ):
        raise ValueError("Invalid master header")
    if type(fps) not in (int, float):
        raise ValueError("Invalid frame rate")
    rate = Fraction(str(fps)).limit_denominator(1_000_000)
    if not frames or rate <= 0 or len(frames) != ceil(master["ticks"] * rate / HZ):
        raise ValueError("Invalid timeline")
    ids = list(range(len(actors)))
    if not actors or [a["id"] for a in actors] != ids:
        raise ValueError("Invalid actor table")
    for actor in actors:
        if (
            type(actor["id"]) is not int
            or type(actor["team"]) is not int
            or not isinstance(actor["role"], str)
            or not actor["role"].strip()
            or type(actor["height"]) not in (float, int)
            or actor["height"] <= 0
        ):
            raise ValueError("Invalid actor attributes")
    last = -1
    for event in master["events"]:
        tick = event["tick"]
        if any(type(event[k]) is not int for k in ("actor", "tick", "frame")):
            raise ValueError("Event indices must be integers")
        frame = min(ceil(tick * rate / HZ), len(frames) - 1)
        if (
            not 0 <= tick < master["ticks"]
            or tick < last
            or not isinstance(event["type"], str)
            or not event["type"].strip()
            or event["actor"] not in [-1, *ids]
            or event["frame"] != frame
        ):
            raise ValueError("Invalid event")
        last = tick
    names = list(master["court"])
    if not names:
        raise ValueError("Missing court geometry")
    for index, frame in enumerate(frames):
        if (
            type(frame["frame"]) is not int
            or frame["frame"] != index
            or abs(frame["time"] - float(index / rate)) > 1e-7
        ):
            raise ValueError("Invalid frame order")
        data = frame["camera"]
        if np.shape(data["K"]) != (3, 3) or np.shape(data["t"]) != (3,):
            raise ValueError("Invalid camera matrix dimensions")
        rotation = np.array(data["R"])
        eye = -rotation.T @ np.array(data["t"])
        camera = Camera(
            width, height, eye, rotation, data["K"][0][0] * 36 / width, tuple(data["distortion"])
        )
        if not np.allclose(camera.metadata()["K"], data["K"], atol=1e-8, rtol=0):
            raise ValueError("Invalid camera intrinsics")
        if set(frame["court"]) != set(names):
            raise ValueError("Court landmark names disagree")
        _check_points(
            camera,
            list(master["court"].values()),
            [frame["court"][key] for key in names],
            len(names),
        )
        if [p["id"] for p in frame["players"]] != ids:
            raise ValueError("Missing or reordered actor")
        for player in frame["players"]:
            for contact in ("feet", "hands"):
                if len(player[contact]) != 2 or any(type(v) is not bool for v in player[contact]):
                    raise ValueError("Invalid contact flags")
            pose = np.asarray(player["simulation_xyz"])
            if pose.shape != (len(JOINTS), 3) or pose.dtype.kind not in "ifu":
                raise ValueError("Malformed simulation pose")
            _check_points(camera, player["xyz"], player["keypoints"], len(JOINTS))
            _check_region(player, width, height, master["masks"])
        ball = frame["ball"]
        if type(ball["owner"]) is not int or ball["owner"] not in [-1, *ids]:
            raise ValueError("Unknown ball owner")
        _check_points(camera, [ball["xyz"]], ball["keypoints"], 1)
        _check_region(ball, width, height, master["masks"])
