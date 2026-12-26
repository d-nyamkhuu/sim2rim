"""Review a defender and an off-ball player with local registered tracks. See docs/FOOTAGE.md."""

import json
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.review_nba_frames import LABEL, J, crop, index, main


def motion(run, floor, i, pid):
    delta = run.pos[i, run.pid] - run.pos[i, pid]
    gap = np.linalg.norm(delta)
    velocity = run.vel[i, pid]
    values = [gap, np.linalg.norm(velocity), velocity @ delta / max(gap, 1e-6)]
    for side in ("l", "r"):
        ends = [J[f"{side}_heel"], J[f"{side}_toe"]]
        shoe = run.joints[max(0, i - 1) : i + 1, pid][:, ends]
        down = shoe[..., 2].max(axis=0) <= floor[pid, ends] + 0.004
        planted = i > 0 and not run.cut[i] and not run.airborne[i - 1 : i + 1, pid].any()
        travel = np.linalg.norm(shoe[-1, :, :2] - shoe[0, :, :2], axis=1)
        values.append(travel[down].min() if planted and down.any() else None)
    return [round(float(v), 4) if v is not None else None for v in values]


def ankles(actor, matrix):
    """COCO ankles in the first source view, omitting occluded and low-confidence observations."""
    joints = actor.get("joints")
    for i in (15, 16):
        if actor.get("hidden") or joints is None or not np.isfinite(joints[i]).all() or joints[i][2] < 0.8:
            yield from (None, None)
        else:
            x, y, z = matrix @ [*joints[i][:2], 1]
            yield from (np.round([x / z, y / z], 2) if abs(z) > 1e-9 else (None, None))


class OffBall:
    filename = "defenders-and-off-ball.mp4"
    slowdown = 2
    viewer: ClassVar = {
        "instructions": "Each step advances one source frame and one frame in both simulations. Use arrow keys to step and Space to play or pause.",
        "alt": "Source, previous and updated simulations of a defender and an off-ball player",
    }

    def __init__(self, root, play, runs, times, size):
        self.rows = json.loads((root / play["tracks"]).read_text())
        self.matrices = np.asarray(json.loads((root / play["court"]).read_text())["to_first_frame"], dtype=float)
        if not self.rows or self.matrices.shape != (len(self.rows), 3, 3) or not np.isfinite(self.matrices).all():
            raise ValueError("Expected one 3x3 registration per tracked frame")
        self.first = self.rows[0]["frame"]
        self.last = self.first + len(self.rows) - 1
        for n, row in enumerate(self.rows, self.first):
            if n != row["frame"] or not 0 <= n < len(times) or not np.isclose(row["t"], times[n], rtol=0, atol=2e-5):
                raise ValueError(f"Missing or misaligned track at frame {n}")
        old, new = runs
        if (
            abs(old.fps - new.fps) > 1e-5
            or old.anchor + self.first < play["release"]
            or old.anchor + self.last - play["release"] >= old.count
        ):
            raise ValueError("Previous render must cover tracks at the updated cadence")
        self.floor = [np.percentile(r.joints[..., 2], 1, axis=0) for r in runs]
        self.span = play.get("span", 0.45 * size[1])
        self.roles = [play["defender"], play["off_ball"]]
        for run in runs:
            for pid in self.roles:
                index(pid, len(run.people), "role")
            if len({run.pid, *self.roles}) != 3:
                raise ValueError("Shooter, defender and off-ball player must be distinct")
        self.columns = []
        for role in ("defender", "off_ball"):
            self.columns.extend(f"broadcast_{role}_{foot}_ankle_{axis}_px" for foot in ("l", "r") for axis in ("x", "y"))
            self.columns.extend(
                f"{stage}_{role}_{field}"
                for stage in ("previous", "updated")
                for field in ("shooter_gap_m", "speed_mps", "velocity_toward_shooter_mps", "l_contact_travel_m", "r_contact_travel_m")
            )

    def draw(self, board, ref, n, runs, ids, cue):
        draw = ImageDraw.Draw(board)
        images = [r.image(i) for r, i in zip(runs, ids)]
        for col, caption in enumerate(("Source", "Previous simulation", "Updated simulation")):
            draw.text((8 + 347 * col, 32), caption, font=LABEL, fill="#b8d7df")
        values = []
        actors = self.rows[n - self.first]["actors"]
        for row, (pid, label) in enumerate(zip(self.roles, ("Defender", "Off-ball player"))):
            actor = actors[row]
            y = 80 + row * 243
            draw.text((8, y - 24), label, font=LABEL)
            board.paste(crop(ref, actor["guide"], actor.get("span", self.span)), (4, y))
            values.extend(ankles(actor, self.matrices[n - self.first]))
            for col, (run, floor, i, image) in enumerate(zip(runs, self.floor, ids, images), 1):
                board.paste(run.subject(image, i, pid), (4 + 347 * col, y))
                values.extend(motion(run, floor, i, pid))
        draw.text((8, 552), cue, font=LABEL)
        return values


if __name__ == "__main__":
    main(OffBall)
