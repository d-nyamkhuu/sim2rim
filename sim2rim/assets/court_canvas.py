"""Unified world-to-pixel court canvas: geometry masks, painted areas, court lines, and floor branding."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .gfx import composite_centered, fit_box, load_font, srgb_u8


class CourtCanvas:
    """Single source of truth for court world-to-pixel transforms, region masks, paint, and line rendering."""

    def __init__(self, court, px_per_m: float = 100.0, margin_m: float = 2.0):
        self.court, self.ppm, self.margin_m = court, float(px_per_m), float(margin_m)
        self.tw, self.th = court.length + 2.0 * self.margin_m, court.width + 2.0 * self.margin_m
        self.w, self.h = int(self.tw * self.ppm), int(self.th * self.ppm)

    extent = property(lambda self: (self.tw, self.th))

    def to_px(self, p) -> tuple[float, float]:
        return ((p[0] + self.tw / 2.0) * self.ppm, (self.th / 2.0 - p[1]) * self.ppm)

    def _draw_keys(self, d, fill) -> None:
        c = self.court
        L, lw = c.length, c.lane_width / 2.0
        for side in (-1, 1):
            bx, ftx = side * L / 2, side * (L / 2 - c.ft_line_from_baseline)
            d.polygon([self.to_px((bx, -lw)), self.to_px((ftx, -lw)), self.to_px((ftx, lw)), self.to_px((bx, lw))], fill=fill)

    def region_mask(self, kind: str) -> np.ndarray:
        """Boolean `(h, w)` mask for court regions (`court`, `apron`, `keys`, `center`, `three`, `arc_out`)."""
        c = self.court
        L, W, im = c.length, c.width, Image.new("L", (self.w, self.h), 0)
        d = ImageDraw.Draw(im)
        if kind in ("court", "apron"):
            d.rectangle([self.to_px((-L / 2, W / 2)), self.to_px((L / 2, -W / 2))], fill=255)
            m = np.asarray(im) > 127
            return ~m if kind == "apron" else m
        if kind == "keys":
            self._draw_keys(d, 255)
            return np.asarray(im) > 127
        if kind == "center":
            r = c.center_circle_radius
            d.ellipse([self.to_px((-r, r)), self.to_px((r, -r))], fill=255)
            return np.asarray(im) > 127
        if kind in ("three", "arc_out"):
            for name, pts, _, _ in c.line_polylines(arc_step_deg=1.0):
                if name.startswith("three_"):
                    d.polygon([self.to_px(p) for p in pts], fill=255)
            inside = np.asarray(im) > 127
            return inside if kind == "three" else (self.region_mask("court") & ~inside)
        raise ValueError(f"Unknown court region {kind!r}")

    def paint_areas(self, pil: Image.Image, style: dict) -> None:
        """Draw apron, keys, center circle, three-point fills, and optional plain-text marks."""
        c = self.court
        L, W = c.length, c.width
        if style.get("apron") is not None:
            mask = Image.new("L", (self.w, self.h), 255)
            ImageDraw.Draw(mask).rectangle([self.to_px((-L / 2, W / 2)), self.to_px((L / 2, -W / 2))], fill=0)
            alpha = float(style.get("apron_alpha", 0.85))
            pil.paste(Image.new("RGB", (self.w, self.h), srgb_u8(style["apron"])), (0, 0), Image.eval(mask, lambda v: int(v * alpha)))
        d = ImageDraw.Draw(pil, "RGBA")
        if style.get("paint") is not None:
            pc = srgb_u8(style["paint"], int(255 * style.get("paint_alpha", 0.9)))
            self._draw_keys(d, pc)
            if style.get("paint_center", True):
                r = c.center_circle_radius
                d.ellipse([self.to_px((-r, r)), self.to_px((r, -r))], fill=pc)
        if style.get("three_paint") is not None:
            tc = srgb_u8(style["three_paint"], 127)
            for name, pts, _, _ in c.line_polylines():
                if name.startswith("three_"):
                    d.polygon([self.to_px(p) for p in pts], fill=tc)
        if style.get("logo_text"):
            f, (cx, cy) = load_font(int(0.9 * self.ppm)), self.to_px((0, 0))
            tb = d.textbbox((0, 0), style["logo_text"], font=f)
            d.text((cx - (tb[2] - tb[0]) / 2, cy - (tb[3] - tb[1]) / 2 - tb[1]), style["logo_text"], font=f,
                   fill=srgb_u8(style.get("logo_color", (0.1, 0.1, 0.4)), 200))
        if style.get("baseline_text"):
            f = load_font(int(0.55 * self.ppm))
            for side in (-1, 1):
                tmp = Image.new("RGBA", (int(W * self.ppm * 0.8), int(0.8 * self.ppm)), (0, 0, 0, 0))
                td = ImageDraw.Draw(tmp)
                tb = td.textbbox((0, 0), style["baseline_text"], font=f)
                td.text(((tmp.width - (tb[2] - tb[0])) / 2, 0), style["baseline_text"], font=f,
                        fill=srgb_u8(style.get("logo_color", (0.1, 0.1, 0.4)), 230))
                composite_centered(pil, tmp.rotate(90 if side < 0 else -90, expand=True), *self.to_px((side * (L / 2 + self.margin_m * 0.55), 0)))

    def draw_lines(self, pil: Image.Image, style: dict, *, only: set[str] | None = None) -> None:
        """Stroke rulebook court lines (all lines, or a subset such as center-line restroking)."""
        d = ImageDraw.Draw(pil, "RGBA")
        lc, lwpx = srgb_u8(style.get("line", (0.97, 0.97, 0.97)), 255), max(2, int(round(self.court.line_width * self.ppm)))
        for name, pts, closed, dashed in self.court.line_polylines(arc_step_deg=1.0):
            if only is not None and name not in only:
                continue
            P = [self.to_px(p) for p in pts] + ([self.to_px(pts[0])] if closed else [])
            if dashed:
                for i in range(0, len(P) - 1, 4):
                    d.line(P[i:i + 3], fill=lc, width=lwpx)
            else:
                d.line(P, fill=lc, width=lwpx, joint="curve")

    def add_volleyball_lines(self, pil: Image.Image, color=(0.1, 0.2, 0.7), badminton: bool = False) -> Image.Image:
        """Overlay multi-use gym volleyball (and optional badminton) markings."""
        d, lw, col = ImageDraw.Draw(pil), max(2, int(0.05 * self.ppm)), srgb_u8(color)
        rect = lambda x0, y0, x1, y1, rgb: d.rectangle([self.to_px((x0, y1)), self.to_px((x1, y0))], outline=rgb, width=lw)
        rect(-9, -4.5, 9, 4.5, col)
        for x in (-3, 0, 3):
            d.line([self.to_px((x, -4.5)), self.to_px((x, 4.5))], fill=col, width=lw)
        if badminton:
            c2 = srgb_u8((0.85, 0.75, 0.1))
            for cx in (-self.court.length / 4 - 1.0, self.court.length / 4 + 1.0):
                rect(cx - 3.05, -6.7, cx + 3.05, 6.7, c2)
                for yy in (0, -1.98, 1.98):
                    d.line([self.to_px((cx - 3.05, yy)), self.to_px((cx + 3.05, yy))], fill=c2, width=lw)
        return pil

    def paste_logo(self, pil: Image.Image, logo: Image.Image, diameter_m: float = 3.5,
                   alpha: float = 0.90, rotation: float = 0.0, style: dict | None = None) -> Image.Image:
        """Composite a team emblem onto center court and re-stroke center lines cleanly over it."""
        dia = max(8, int(round(diameter_m * self.ppm)))
        im = fit_box(logo.convert("RGBA"), dia, dia)
        if rotation:
            im = im.rotate(rotation, Image.BICUBIC, expand=True)
        if alpha < 0.999:
            im.putalpha(im.getchannel("A").point(lambda v: int(v * alpha)))
        composite_centered(pil, im, *self.to_px((0, 0)))
        if style is not None:
            self.draw_lines(pil, style, only={"midcourt", "center_circle", "center_inner_circle"})
        return pil
