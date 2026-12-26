"""Court measurements in metres. The floor centre is (0, 0, 0), Z points up."""

from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class Court:
    """The rim and board describe the positive X end. Mirror X for the other."""

    arc: float
    corner: float
    lane_width: float
    length: float = 28.6512
    width: float = 15.24
    free_throw: float = 5.7912  # from the baseline
    rim: tuple[float, float, float] = (12.7254, 0.0, 3.048)
    board: float = 13.1064
    circle: float = 1.8288
    restricted: float = 1.2192

    def landmarks(self) -> dict[str, list[float]]:
        """Floor intersections and basket centres, named by world direction."""
        end = self.length / 2
        edge = self.width / 2
        line = end - self.free_throw
        radius_x, _, height = self.rim
        join = radius_x - sqrt(self.arc**2 - self.corner**2)
        points = {"center": [0.0, 0.0, 0.0]}
        for s, side in ((-1, "west"), (1, "east")):
            points[f"{side}_rim"] = [s * radius_x, 0.0, height]
            points[f"{side}_arc"] = [s * (radius_x - self.arc), 0.0, 0.0]
            points[f"{side}_free_throw"] = [s * line, 0.0, 0.0]
            points[f"{side}_restricted"] = [s * (radius_x - self.restricted), 0.0, 0.0]
            for d, name in ((-1, "south"), (1, "north")):
                for kind, x, y in (
                    ("corner", end, edge),
                    ("lane", end, self.lane_width / 2),
                    ("elbow", line, self.lane_width / 2),
                    ("three", end, self.corner),
                    ("join", join, self.corner),
                ):
                    points[f"{side}_{name}_{kind}"] = [s * x, d * y, 0.0]
        for d, name in ((-1, "south"), (1, "north")):
            points[f"{name}_midline"] = [0.0, d * edge, 0.0]
        return points


COURTS = {
    "nba": Court(7.239, 6.7056, 4.8768),
    "wnba": Court(6.75005, 6.7056, 4.8768),
    "ncaa": Court(6.75005, 6.600825, 3.6576),
    "fiba": Court(
        6.75,
        6.60,
        4.9,
        length=28.0,
        width=15.0,
        free_throw=5.8,
        rim=(12.425, 0.0, 3.05),
        board=12.8,
        circle=1.8,
        restricted=1.3,
    ),
}
