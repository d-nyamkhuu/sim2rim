"""Pixel-centre software rasterization for instance masks and visibility."""

from functools import lru_cache
from itertools import pairwise

import numpy as np

from ..engine.dimensions import board_faces
from ..engine.physics import RADIUS
from .camera import Camera


def triangulate(faces):
    """Fan triangulate skin quads and convex cap polygons."""
    return np.array(
        [(face[0], v, w) for face in faces for v, w in pairwise(face[1:])], dtype=np.int32
    )


@lru_cache(maxsize=4)
def ball_mesh(radius=RADIUS):
    rings, segments = 24, 40
    theta, phi = np.meshgrid(
        np.arange(segments) * 2 * np.pi / segments, np.linspace(0.0, np.pi, rings + 1)
    )
    vertices = radius * np.stack(
        (np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)), axis=-1
    ).reshape(-1, 3)
    quads = []
    for i in range(rings * segments):
        j = i + 1 if (i + 1) % segments else i + 1 - segments
        quads.append((i, j, j + segments, i + segments))
    return vertices, triangulate(quads)


def _clip(vertices, faces, depths, near=0.1):
    """Clip only triangles crossing the sensor's near plane."""
    outside = (depths < near)[faces]
    if not outside.any():
        return vertices, faces
    crossing = outside.any(1) & ~outside.all(1)
    new_vertices, new_faces = [], []
    for face in faces[crossing]:
        polygon = []
        for a, b in zip(face, np.roll(face, -1)):
            if depths[a] >= near:
                polygon.append(a)
            if (depths[a] >= near) != (depths[b] >= near):
                fraction = (near - depths[a]) / (depths[b] - depths[a])
                polygon.append(len(vertices) + len(new_vertices))
                new_vertices.append(vertices[a] + fraction * (vertices[b] - vertices[a]))
        new_faces.append(polygon)
    faces = faces[~outside.any(1)]
    if new_faces:
        vertices = np.concatenate([vertices, new_vertices])
        faces = np.concatenate([faces, triangulate(new_faces)])
    return vertices, faces


@lru_cache(maxsize=2)
def _source_pixels(width, height, lens, distortion):
    """Nearest physical sensor pixel per output pixel, or -1 for the black border."""
    camera = Camera(width, height, np.zeros(3), np.eye(3), lens, distortion)
    lookup = np.empty((height, width), dtype=np.int32)
    for start in range(0, height, 128):
        rows = lookup[start : start + 128]
        y, x = np.indices(rows.shape)
        source = camera.undistort(np.stack((x, y + start), axis=-1) + 0.5)
        u, v = np.floor(source).astype(int).transpose(2, 0, 1)
        valid = (u >= 0) & (v >= 0) & (u < width) & (v < height)
        rows[:] = np.where(valid, v * width + u, -1)
    return lookup


class Raster:
    """A nearest-surface depth buffer, with -1 reserved for the background."""

    def __init__(self, camera: Camera):
        self.camera = camera
        self._mapped = False
        self.depth = np.full((camera.height, camera.width), np.inf)
        self.ids = np.full(self.depth.shape, -1, dtype=np.int32)

    def draw(self, index, vertices, faces):
        """Project, cull and rasterize both sides. Earlier instances win ties."""
        if self._mapped:
            raise ValueError("Draw all instances before sampling the distorted sensor")
        camera = self.camera
        depth = (vertices - camera.eye) @ camera.rotation[2]
        if depth.max() < 0.1:
            return
        vertices, faces = _clip(vertices, faces, depth)
        uv, depth = camera.project(vertices, pinhole=True)
        if not len(faces):
            return
        triangles = uv[faces]
        # Enumerate each clipped triangle's bounding rectangle at pixel centres.
        bounds = [camera.width, camera.height]
        lo = np.ceil(triangles.min(1) - 0.5).clip(0, bounds).astype(int)
        hi = np.floor(triangles.max(1) + 0.5).clip(0, bounds).astype(int)
        sizes = (hi - lo).clip(min=0)
        area = sizes.prod(1)
        ends = np.cumsum(area)
        # Limit scratch space even for large or nearly edge-on surfaces.
        for start in range(0, ends[-1], 100_000):
            flat = np.arange(start, min(ends[-1], start + 100_000))
            which = np.searchsorted(ends, flat, side="right")
            offset = flat - (ends[which] - area[which])
            y, x = np.divmod(offset, sizes[which, 0])
            x += lo[which, 0]
            y += lo[which, 1]
            ax, ay, bx, by, cx, cy = triangles[which].reshape(-1, 6).T
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            reciprocal = np.divide(1.0, den, out=np.zeros_like(den), where=abs(den) > 1e-10)
            dx, dy = x + 0.5 - cx, y + 0.5 - cy
            a = ((by - cy) * dx + (cx - bx) * dy) * reciprocal
            b = ((cy - ay) * dx + (ax - cx) * dy) * reciprocal
            c = 1 - a - b
            hit = (reciprocal != 0) & (a >= -1e-8) & (b >= -1e-8) & (c >= -1e-8)
            x, y = x[hit], y[hit]
            za, zb, zc = depth[faces[which[hit]]].T
            z = 1 / (a[hit] / za + b[hit] / zb + c[hit] / zc)
            closer = z < self.depth[y, x]
            self.ids[y[closer], x[closer]] = index
            np.minimum.at(self.depth, (y, x), z)

    def _map_sensor(self):
        camera = self.camera
        if not self._mapped and any(camera.distortion):
            # Warp categorical masks with nearest sampling. This follows the
            # RGB inverse ray map without interpolating identity or depth.
            source = _source_pixels(
                camera.width, camera.height, camera.lens, tuple(camera.distortion)
            )
            self.ids = np.where(source >= 0, self.ids.ravel()[source], -1)
            self.depth = np.where(source >= 0, self.depth.ravel()[source], np.inf)
            self._mapped = True

    def keypoints(self, xyz, index, tolerance):
        """Visibility is 0 outside the frame, 1 occluded, 2 visible."""
        self._map_sensor()
        uv, z = self.camera.project(xyz)
        within = (
            (z >= 0.1) & (uv >= 0).all(1) & (uv < [self.camera.width, self.camera.height]).all(1)
        )
        v = np.zeros(len(z), dtype=int)
        x, y = uv[within].astype(int).T
        near = self.depth[y, x]
        allowance = np.broadcast_to(tolerance, z.shape)[within]
        own = self.ids[y, x] == index
        visible = z[within] <= near + np.where(own, allowance, 0.002)
        v[within] = 1 + visible
        return [[float(u), float(w), int(k)] for (u, w), k in zip(uv, v)]

    def region(self, index, masks):
        self._map_sensor()
        mask = self.ids == index
        xs = np.flatnonzero(mask.any(0))
        ys = np.flatnonzero(mask.any(1))
        result = {"bbox": [0, 0, 0, 0]}
        if xs.size:
            result["bbox"] = [
                int(xs[0]),
                int(ys[0]),
                int(xs[-1] + 1 - xs[0]),
                int(ys[-1] + 1 - ys[0]),
            ]
        if masks:
            pixels = mask.ravel(order="F")
            flips = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
            counts = np.diff(flips, prepend=0, append=len(pixels)).tolist()
            if pixels[0]:
                counts.insert(0, 0)
            result["mask"] = {"size": list(mask.shape), "counts": counts}
        return result


@lru_cache(maxsize=4)
def basket_mesh(court):
    """Opaque hardware from the procedural venue, excluding clear glass and cord."""
    vertices, faces = [], []
    corners = (
        np.array([(x, y, z) for z in (-1, 1) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
        * 0.5
    )

    def box(x, y, z, w, d, h):
        base = len(vertices)
        vertices.extend(corners * (w, d, h) + (x, y, z))
        for face in (
            (0, 1, 2, 3),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ):
            faces.append(tuple(base + i for i in face))

    h = court.rim[2]
    for side in (-1, 1):
        b = side * court.board
        post = side * (court.length / 2 + 1.25)
        for label, quad in board_faces(court, side):
            if label != "glass":
                base = len(vertices)
                vertices.extend(quad)
                faces.append(tuple(range(base, base+4)))
        for d in (-1, 1):
            box(b, d * 0.29, h + 0.235, 0.024, 0.040, 0.46)
            box(b, 0, h + 0.235 + d * 0.21, 0.024, 0.61, 0.04)
        box(b - side * 0.074, 0, h - 0.02, 0.18, 0.16, 0.08)
        box(post, 0, 1.45, 0.60, 1.04, 2.91)
        box(post, 0, 1.9, 0.36, 0.51, 3.8)
        box((b + post) / 2, 0, h + 0.38, abs(b - post), 0.27, 0.26)
        base = len(vertices)
        for i, theta in enumerate(np.arange(96) * np.pi / 48):
            for j, phi in enumerate(np.arange(8) * np.pi / 4):
                r = court.rim_radius + court.rim_tube * (1 + np.cos(phi))
                vertices.append(
                    (
                        side * court.rim[0] + r * np.cos(theta),
                        r * np.sin(theta),
                        h + court.rim_tube * np.sin(phi),
                    )
                )
                faces.append(
                    tuple(
                        base + (a % 96) * 8 + k % 8
                        for a, k in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
                    )
                )
    return np.array(vertices), triangulate(faces)
