"""Court measurements in metres. The floor centre is (0, 0, 0), Z points up."""

from dataclasses import dataclass
from math import sqrt


from functools import lru_cache

import numpy as np

from sim2rim.core.court import COURTS as SPECS, CourtSpec, get_court


@dataclass(frozen=True)
class Court(CourtSpec):
    """The production measurements with native aliases and venue boundaries."""

    environment: str | None = None

    @property
    def rim(self):
        return self.basket_x(1), 0., self.rim_height

    @property
    def board(self):
        return self.backboard_x(1)

    @property
    def setback(self):
        return self.basket_from_baseline - self.backboard_from_baseline

    @property
    def walls(self):
        dx, dy = (2.25, 1.6) if self.environment in ("gym", "practice") else (4., 4.)
        return self.half_length + dx, self.half_width + dy

    @property
    def arc(self):
        return self.three_radius

    @property
    def corner(self):
        return self.three_corner_dist

    @property
    def free_throw(self):
        return self.ft_line_from_baseline

    @property
    def circle(self):
        return self.center_circle_radius

    @property
    def restricted(self):
        return self.restricted_radius

    def board_profile(self):
        if self.board_shape == "fan":
            return self.fan_profile()
        w, z = self.backboard_width/2, self.backboard_bottom
        return np.array([[-w, z], [w, z], [w, z+self.backboard_height], [-w, z+self.backboard_height]])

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


@lru_cache(maxsize=32)
def court_for(name="nba", board_shape="rect", environment=None):
    if board_shape not in ("rect", "fan"):
        raise ValueError("Expected rect or fan backboard")
    return Court(**get_court(name, board_shape).to_dict(), environment=environment)


COURTS = {name: court_for(name) for name in SPECS}


def recorded_court(metadata):
    return court_for(metadata.get("court", "nba"), metadata.get("board_shape", "rect"),
                     metadata.get("environment"))
