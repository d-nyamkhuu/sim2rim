"""Square-pixel calibrated views shared between Blender and data consumers."""

import itertools
from dataclasses import dataclass

import numpy as np

from ..engine.dimensions import COURTS
from ..engine.timeline import HZ, JOINTS, Replay

# Eye directions in court coordinates, horizontal aim follows the play.
_DIRECTIONS = {
    "broadcast": (-0.28, -1.0, 0.63),
    "side": (0.48, -1.0, 0.23),
    "reverse": (0.42, 1.0, 0.62),
    "baseline": (1.0, -0.31, 0.3),
    "baseline_reverse": (-1.0, 0.31, 0.3),
    "corner": (0.91, -1.0, 0.54),
    "corner_reverse": (-0.91, 1.0, 0.54),
    "overhead": (0.0, 0.0, 1.0),
    "wide": (0.0, -1.0, 0.95),
    "rail": (0.0, -1.0, 0.17),
    "follow": (-0.55, -1.0, 0.41),
    "high": (0.1, 1.0, 1.48),
    "endline": (1.0, 0.08, 1.06),
}
VIEWS = (*_DIRECTIONS, "director")
ZERO = (0.0,) * 5


def _distort(xy, coefficients):
    k1, k2, p1, p2, k3 = coefficients
    x, y = np.moveaxis(xy, -1, 0)
    r2 = x * x + y * y
    scale = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.stack(
        (
            x * scale + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * scale + 2 * p2 * x * y + p1 * (r2 + 2 * y * y),
        ),
        axis=-1,
    )


@dataclass(frozen=True)
class Camera:
    """R maps world to right/down/forward axes. Pixel centres start at (0.5, 0.5)."""

    width: int
    height: int
    eye: np.ndarray
    rotation: np.ndarray
    lens: float  # mm on a horizontal 36 mm sensor
    distortion: tuple = ZERO
    shot: str = "custom"

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.width, self.height)):
            raise ValueError("Invalid image size")
        if (
            not np.isfinite(self.lens)
            or self.lens <= 0
            or self.eye.shape != (3,)
            or not np.isfinite(self.eye).all()
            or self.rotation.shape != (3, 3)
            or not np.allclose(self.rotation @ self.rotation.T, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(self.rotation), 1)
            or np.shape(self.distortion) != (5,)
            or not np.isfinite(self.distortion).all()
        ):
            raise ValueError("Invalid calibration")

    @property
    def focal(self):
        return self.width * self.lens / 36

    @property
    def center(self):
        return np.array((self.width / 2, self.height / 2))

    @property
    def blender_matrix(self):
        matrix = np.eye(4)
        matrix[:3, :3] = self.rotation.T * (1.0, -1.0, -1.0)
        matrix[:3, 3] = self.eye
        return matrix

    def metadata(self):
        f = self.focal
        cx, cy = self.center
        return {
            "K": [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]],
            "R": self.rotation.tolist(),
            "t": (-self.rotation @ self.eye).tolist(),
            "distortion": list(self.distortion),
            "shot": self.shot,
        }

    def project(self, xyz, *, pinhole=False):
        """Return continuous pixel coordinates and signed axial depth in metres."""
        local = (np.asarray(xyz) - self.eye) @ self.rotation.T
        depth = local[..., 2]
        xy = local[..., :2] / np.where(depth > 0, depth, 1.0)[..., None]
        pixels = self.center + self.focal * xy
        if not pinhole and any(self.distortion):
            # The source image has a finite sensor. Rays outside that sensor
            # cannot be recovered, even where the radial polynomial folds back.
            inside = (pixels >= 0).all(-1) & (pixels < (self.width, self.height)).all(-1)
            distorted = _distort(np.where(inside[..., None], xy, 0.0), self.distortion)
            pixels = np.where(inside[..., None], self.center + self.focal * distorted, pixels)
        return np.where((depth > 0)[..., None], pixels, 0.0), depth

    def undistort(self, uv):
        """Invert the calibrated lens model at measured pixels."""
        if not any(self.distortion):
            return np.asarray(uv)
        measured = (np.asarray(uv) - self.center) / self.focal
        xy = measured.copy()
        k1, k2, p1, p2, k3 = self.distortion
        for _ in range(20):
            x, y = np.moveaxis(xy, -1, 0)
            r2 = x * x + y * y
            scale = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            slope = 2 * (k1 + r2 * (2 * k2 + 3 * r2 * k3))
            # Newton iteration using the symmetric distortion Jacobian.
            a = scale + slope * x * x + 2 * p1 * y + 6 * p2 * x
            b = slope * x * y + 2 * p1 * x + 2 * p2 * y
            c = scale + slope * y * y + 2 * p2 * x + 6 * p1 * y
            det = a * c - b * b
            if np.any(det <= 0) or np.any(a <= 0):
                break
            residual = measured - _distort(xy, self.distortion)
            if np.all(np.abs(residual) * self.focal < 1e-5):
                return xy * self.focal + self.center
            u, v = np.moveaxis(residual, -1, 0)
            xy += np.stack(((c * u - b * v) / det, (a * v - b * u) / det), axis=-1)
        raise ValueError("Distortion is not invertible in this field of view")

    def distort_image(self, image):
        """Inverse-map a pinhole RGB render with bilinear sampling and a black border."""
        if image.shape[:2] != (self.height, self.width) or image.ndim != 3:
            raise ValueError("Image dimensions must match the calibration")
        if not any(self.distortion):
            return image
        out = np.empty_like(image)
        for row in range(0, self.height, 128):
            target = out[row : row + 128]
            y, x = np.indices(target.shape[:2])
            uv = self.undistort(np.stack((x, y + row), axis=-1) + 0.5) - 0.5
            x, y = np.moveaxis(uv, -1, 0)
            i, j = np.floor(uv).astype(int).transpose(2, 0, 1)
            rgb = np.zeros(target.shape, float)
            for a, b in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)):
                valid = (a >= 0) & (a < self.width) & (b >= 0) & (b < self.height)
                weight = (1 - abs(x - a)) * (1 - abs(y - b))
                rgb[valid] += weight[valid, None] * image[b[valid], a[valid]]
            target[:] = np.rint(rgb) if image.dtype.kind in "iu" else rgb
        return out


def _shot(points, fps, name, width, height, distortion, scenario, rim, peak):
    direction = np.array(_DIRECTIONS[name])
    layup = scenario == "layup" and name == "side"
    if layup:
        direction = np.array([0.78, -1.0, 0.22])
    direction /= np.linalg.norm(direction)
    right = np.cross([0, 0, 1], direction)
    if name == "overhead":
        right = np.array((1.0, 0.0, 0.0))
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(right, direction), -direction])
    span = None
    duration = 0.32
    if name in ("broadcast", "side"):
        close = name == "side"
        target = points[:, -1].astype(float)
        if close:
            target[:, 0] = np.clip(target[:, 0], -13.6, 13.6)
            target[:, 1] *= 0.89
            target[:, 2] = np.maximum(1.48, 0.48 * target[:, 2])
        else:
            target[:, 0] = np.clip(target[:, 0], -8.7, 8.7)
            target[:, 1] = np.clip(target[:, 1] * 0.58, -2.4, 2.4)
            target[:, 2] = 1.30
        if layup:
            # Include the cutter's landing and the near defender during the return pass.
            center = points[:, :-1].reshape(len(points), -1, len(JOINTS), 3)[:, :2, 0, :2].mean(1)
            target[:, :2] = 0.36 * target[:, :2] + 0.64 * center
            target[:, 2] = np.maximum(1.18, 0.48 * points[:, -1, 2])
        duration = 0.37 if close else 0.60
        span = max(7.25, peak * 2.1 + 1.0) if close else 18.8
        if layup:
            span = max(8.8, span)
    elif name == "follow":
        target = points[:, -1].copy()
        target[:, 2] = np.maximum(target[:, 2] * 0.65, 1.35)
        span = 8.2
    elif name == "wide":
        target = np.broadcast_to((0.0, 0.0, 1.0), (len(points), 3))
        span = max(41.0, width / height * 21.0)
    else:
        if scenario == "layup":
            basket = np.broadcast_to((rim[0], 0.0, rim[2] + 0.60), (len(points), 1, 3))
            points = np.concatenate([points, basket], axis=1)
        lo, hi = points.min(1), points.max(1)
        if scenario != "outlet":
            lo[:] = lo.min(0)
            hi[:] = hi.max(0)
        target = (lo + hi) / 2
    half = max(1, round(fps * duration))
    window = np.hanning(2 * half + 1)
    target = np.stack(
        [
            np.convolve(np.pad(axis, half, mode="edge"), window / window.sum(), "valid")
            for axis in target.T
        ],
        axis=-1,
    )
    lens = 56.0
    if span is None:
        local = (points - target[:, None]) @ rotation.T
        bounds = np.maximum(abs(local[..., 0]), abs(local[..., 1]) * width / height)
        extent = np.max(2 * bounds - local[..., 2] * 36 / lens)
        span = max(6.2, extent * 1.12 + 1.0)
    offset = direction * (span * lens / 36)
    return [
        Camera(width, height, center + offset, rotation, lens, distortion, name)
        for center in target
    ]


def camera_track(replay: Replay, fps, view, width, height, *, distortion=ZERO, samples=None):
    """Plan shots independently within each cut, shared by rasterization and labels."""
    if view not in VIEWS:
        raise ValueError(f"Unknown camera {view!r}")
    if samples is None:
        samples = replay.sample(fps)
    time = samples["time"]
    points = np.concatenate(
        (samples["joints"].reshape(len(time), -1, 3), samples["ball"][:, None]), axis=1
    )
    cuts = set(np.searchsorted(time, np.array(replay.meta.get("cuts", [])) / HZ))
    shots = ("broadcast", "side", "corner", "high") if view == "director" else (view,)
    if view == "director":
        cuts.update(np.searchsorted(time, np.arange(3.0, time[-1], 3.0)))
    boundaries = sorted(cuts | {0, len(time)})
    court = COURTS[replay.meta.get("court", "nba")]
    track = []
    for number, (start, stop) in enumerate(itertools.pairwise(boundaries)):
        track.extend(
            _shot(
                points[start:stop],
                fps,
                shots[number % len(shots)],
                width,
                height,
                tuple(map(float, distortion)),
                replay.meta["scenario"],
                replay.meta.get("rim", court.rim),
                float(samples["ball"][start:stop, 2].max()),
            )
        )
    return track
