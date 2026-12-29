"""Shared PIL/NumPy 2D graphics toolkit: fonts, colors, styled text, warps, morphology, noise, parallel map."""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

LIGHT, DARK = (0.97, 0.97, 0.95), (0.05, 0.05, 0.07)
WHITE, BLACK = (0.97, 0.97, 0.97), (0.04, 0.04, 0.05)
SILVER, GOLD = (0.72, 0.74, 0.77), (0.88, 0.68, 0.16)
VENDORED_FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "DejaVuSans-Bold.ttf")
FONT_CANDIDATES = (
    VENDORED_FONT,  # shipped with the package so textures do not depend on the host's fonts
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/Library/Fonts/Arial Bold.ttf",
)


@lru_cache(maxsize=64)
def load_font(size: int):
    size = max(6, int(size))
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    try:
        import matplotlib
        return ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf"), size)
    except Exception:  # noqa: BLE001 - any broken font install falls back
        _warn_default_font()
        try:
            return ImageFont.load_default(size)
        except TypeError:
            return ImageFont.load_default()


@lru_cache(maxsize=1)
def _warn_default_font() -> None:
    import warnings
    warnings.warn(f"sim2rim: no TrueType font found (expected {VENDORED_FONT}); falling back to PIL's default font, "
                  "so rendered text will differ from other hosts", RuntimeWarning, stacklevel=3)


def embolden_width(f, px: int) -> int:
    try:
        name = " ".join(str(x) for x in f.getname()).lower()
    except Exception:  # noqa: BLE001 - unnamed fonts count as regular
        return 0
    return 0 if any(k in name for k in ("bold", "black", "heavy")) else max(1, int(round(px * 0.03)))


def srgb_u8(c, a: int | None = None) -> tuple[int, ...]:
    rgb = tuple(int(max(0, min(255, round(float(v) * 255.0)))) for v in c[:3])
    return rgb if a is None else rgb + (int(a),)


def luminance(c) -> float:
    """Linear WCAG relative luminance in [0, 1] for sRGB color."""
    v = np.clip(np.asarray(c[:3], dtype=float), 0.0, 1.0)
    return float(np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722]))


def wcag_contrast(a, b) -> float:
    la, lb = luminance(a), luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


color_dist = lambda a, b: float(np.abs(np.asarray(a[:3], float) - np.asarray(b[:3], float)).max())
mix_rgb = lambda a, b, t: tuple(float(a[i] * (1.0 - t) + b[i] * t) for i in range(3))


def pick_ink(bg, *cands, min_contrast: float = 3.2) -> tuple[float, ...]:
    """First candidate color that reads cleanly on `bg`; falls back to LIGHT or DARK."""
    for c in cands:
        if c is not None and wcag_contrast(c, bg) >= min_contrast:
            return tuple(float(v) for v in c[:3])
    return LIGHT if wcag_contrast(LIGHT, bg) >= wcag_contrast(DARK, bg) else DARK


def team_palette(identity: dict) -> tuple[tuple, tuple, tuple, tuple]:
    """Return `(primary, secondary, light, dark)` with guaranteed contrast between primary & secondary."""
    p, s = tuple(identity["primary"]), tuple(identity["secondary"])
    dark = mix_rgb(p, (0, 0, 0), 0.78) if 0.02 < luminance(p) < 0.35 else DARK
    if wcag_contrast(p, s) < 2.6:
        s = LIGHT if wcag_contrast(LIGHT, p) >= wcag_contrast(dark, p) else dark
    return p, s, LIGHT, dark


def morph_mask(mask: Image.Image, r: int, *, op: str = "dilate") -> Image.Image:
    """Box dilation or erosion of an `L` mask by radius `r`."""
    if (r := int(round(r))) <= 0:
        return mask
    fn = cv2.dilate if op == "dilate" else cv2.erode
    return Image.fromarray(fn(np.asarray(mask, np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0 if op == "dilate" else 255), "L")


def solid_rgba(mask: Image.Image, color) -> Image.Image:
    im = Image.new("RGBA", mask.size, srgb_u8(color, 255))
    im.putalpha(mask)
    return im


def keyline(im: Image.Image, radius: int, color) -> Image.Image:
    """Add an outer outline around an RGBA image."""
    r = max(1, int(radius))
    bg = Image.new("RGBA", (im.width + 2 * r, im.height + 2 * r), (0, 0, 0, 0))
    bg.paste(im, (r, r))
    out = solid_rgba(morph_mask(bg.getchannel("A"), r, op="dilate"), color)
    out.alpha_composite(bg)
    return out


def text_img(text: str, px: int, fill, outline=None, ow: float = 0.0, outline2=None, ow2: float = 0.0,
             shadow=None, sh: tuple[float, float] = (0.05, 0.06), spacing: float = 0.0) -> Image.Image:
    """Tightly cropped RGBA image of a single text line."""
    px = max(6, int(px))
    f = load_font(px)
    e, o1, o2 = embolden_width(f, px), (int(round(ow * px)) if outline is not None else 0), (int(round(ow2 * px)) if outline2 is not None else 0)
    sx, sy = (int(sh[0] * px), int(sh[1] * px)) if shadow is not None else (0, 0)
    sp = spacing * px
    adv = [f.getlength(ch) + sp for ch in text]
    tw = int(sum(adv) - sp) if text else 1
    pad = o1 + o2 + e + int(px * 0.2) + max(abs(sx), abs(sy))
    img = Image.new("RGBA", (tw + 2 * pad + px // 2, int(px * 1.5) + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def _run(col, stroke, off=(0, 0)):
        rgba, x, y = srgb_u8(col, 255), pad + off[0], pad + off[1]
        if sp == 0:
            d.text((x, y), text, font=f, fill=rgba, stroke_width=stroke, stroke_fill=rgba)
            return
        for ch, a in zip(text, adv):
            d.text((x, y), ch, font=f, fill=rgba, stroke_width=stroke, stroke_fill=rgba)
            x += a

    if shadow is not None:
        _run(shadow, o1 + o2 + e, (sx, sy))
    if o2:
        _run(outline2, o1 + o2 + e)
    if o1:
        _run(outline, o1 + e)
    _run(fill, e)
    return img.crop(bb) if (bb := img.getbbox()) else img


def fit_box(im: Image.Image, maxw: float, maxh: float, stretch: float = 1.0) -> Image.Image:
    k = min(maxw / max(im.width, 1), maxh / max(im.height, 1))
    kw, kh = min(maxw / max(im.width, 1), k * stretch), min(maxh / max(im.height, 1), k * stretch)
    return im.resize((max(1, int(im.width * kw)), max(1, int(im.height * kh))), Image.LANCZOS)


def composite_centered(canvas: Image.Image, im: Image.Image, cx: float, cy: float) -> None:
    x0, y0 = int(round(cx - im.width / 2)), int(round(cy - im.height / 2))
    bx0, by0, bx1, by1 = max(0, -x0), max(0, -y0), min(im.width, canvas.width - x0), min(im.height, canvas.height - y0)
    if bx1 <= bx0 or by1 <= by0:
        return
    if (bx0, by0, bx1, by1) != (0, 0, im.width, im.height):
        im = im.crop((bx0, by0, bx1, by1))
    if canvas.mode == "RGBA":
        canvas.alpha_composite(im, (x0 + bx0, y0 + by0))
    else:
        canvas.paste(im, (x0 + bx0, y0 + by0), im)


def paste_fit(canvas: Image.Image, im: Image.Image, maxw: float, maxh: float, cx: float, cy: float) -> None:
    """Scale `im` to fit `(maxw, maxh)` and composite it centered at `(cx, cy)`."""
    composite_centered(canvas, fit_box(im, maxw, maxh), cx, cy)


def clip_put(canvas: Image.Image, layer: Image.Image, mask: Image.Image) -> None:
    lay = layer.copy()
    lay.putalpha(ImageChops.multiply(lay.getchannel("A"), mask))
    canvas.alpha_composite(lay)


def shear_italic(im: Image.Image, k: float) -> Image.Image:
    if abs(k) < 1e-3:
        return im
    w, h = im.size
    return im.transform((w + int(abs(k) * h) + 1, h), Image.AFFINE, (1, k, -k * h if k > 0 else 0, 0, 1, 0), Image.BICUBIC)


def _bilinear_sample_rgba(arr: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> Image.Image:
    pre = arr.astype(np.float32, copy=True)
    pre[..., :3] *= pre[..., 3:4]
    out = cv2.remap(pre, sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0, 0.0))
    a = np.clip(out[..., 3:4], 0.0, 1.0)
    rgb = np.where(a > 1e-4, np.clip(out[..., :3] / np.maximum(a, 1e-4), 0.0, 1.0), 0.0)
    res = Image.fromarray((np.concatenate([rgb, a], -1) * 255.0).clip(0, 255).astype(np.uint8), "RGBA")
    return res.crop(bb) if (bb := res.getbbox()) else res


def warp_arch(im: Image.Image, amount: float, *, mode: str = "circular", valley: bool = False) -> Image.Image:
    """Arch-warp an RGBA text image (`mode='circular'` uses degrees; `mode='parabolic'` uses pixel rise)."""
    if mode == "parabolic":
        if (rise := int(round(amount))) <= 1:
            return im
        arr = np.asarray(im, np.float32) / 255.0
        h, w = arr.shape[:2]
        dy = rise * (np.linspace(-1.0, 1.0, w, dtype=np.float32) ** 2)
        yy, xx = np.mgrid[0:h + rise, 0:w].astype(np.float32)
        return _bilinear_sample_rgba(arr, xx, yy - dy[None])
    if valley:
        im = im.transpose(Image.FLIP_TOP_BOTTOM)
    arr = np.asarray(im, np.float32) / 255.0
    h, w, theta = arr.shape[0], arr.shape[1], math.radians(max(10.0, min(170.0, float(amount))))
    R = w / theta
    r_out, r_in = R + h / 2.0, max(2.0, R - h / 2.0)
    ow, oh = int(math.ceil(2.0 * r_out * math.sin(theta / 2.0))) + 4, int(math.ceil(r_out - r_in * math.cos(theta / 2.0))) + 4
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    dx, dy = xx - ow / 2.0, r_out + 2.0 - yy
    res = _bilinear_sample_rgba(arr, (np.arctan2(dx, dy) / theta + 0.5) * (w - 1), (r_out - np.hypot(dx, dy)) / max(r_out - r_in, 1.0) * (h - 1))
    return res.transpose(Image.FLIP_TOP_BOTTOM) if valley else res


def smooth_noise(rng, h: int, w: int, cell: float) -> np.ndarray:
    """Zero-mean smooth float32 noise field of shape `(h, w)` upsampled from a coarse grid."""
    g = rng.normal(0.0, 1.0, (max(2, int(round(h / max(cell, 1.0)))), max(2, int(round(w / max(cell, 1.0)))))).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def parallel_map(fn, items, *, max_workers: int = 8) -> list:
    items = list(items)
    raw = os.environ.get("SIM2RIM_THREADS", "").strip()
    env_cap = max(1, int(raw)) if raw.isdigit() and int(raw) > 0 else (os.cpu_count() or 1)
    workers = min(max_workers, env_cap, len(items))
    if workers <= 1 or len(items) < 4:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))
