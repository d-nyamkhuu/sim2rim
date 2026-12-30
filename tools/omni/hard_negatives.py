"""Synthetic hard-negative generator for Sim2Rim-Omni ball & holder robustness.

Pure sim2rim domain randomization (zero real-footage labels) that teaches
high_res_stem, Box-DETR (det_ball + det_holder), and Temporal Ball (TMP + ConvGRU)
to reject basketball-like distractors while boosting stationary held-ball recall:

  1. Adversarial team chest logos (Phoenix Suns orange sunburst, shaded basketball
     emblems, ringed orange-gold crests) rendered consistently across temporal frames
     so they move rigidly with the player's torso at real running speed.
  2. Wrestling / screen warm-tan shoulder/head blobs near closely spaced players.
  3. Arena / crowd / sideline / scorebug orange ball-sized circles.

Also returns exact normalized distractor centers ``(K_hn, 2)`` so the training loss
can apply direct hard-negative suppression on the ball heatmap, det_ball queries,
and det_holder logits at every pasted distractor.
"""
from __future__ import annotations

import math
import cv2
import numpy as np

MAX_HN_POINTS = 12


def _blend_patch(img: np.ndarray, patch: np.ndarray, alpha: np.ndarray, x0: int, y0: int) -> None:
    """Alpha-blend ``patch`` (ph, pw, 3) uint8 onto ``img`` (H, W, 3) uint8 in-place."""
    ih, iw = img.shape[:2]
    ph, pw = patch.shape[:2]
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    w_c = min(pw - sx0, iw - dx0)
    h_c = min(ph - sy0, ih - dy0)
    if w_c <= 0 or h_c <= 0:
        return
    roi = img[dy0 : dy0 + h_c, dx0 : dx0 + w_c].astype(np.float32)
    src = patch[sy0 : sy0 + h_c, sx0 : sx0 + w_c].astype(np.float32)
    a = alpha[sy0 : sy0 + h_c, sx0 : sx0 + w_c, None]
    img[dy0 : dy0 + h_c, dx0 : dx0 + w_c] = np.clip(roi * (1.0 - a) + src * a, 0.0, 255.0).astype(np.uint8)


def _render_logo_sprite(
    rng: np.random.Generator,
    radius: int,
    style: int,
    base_rgb: tuple[int, int, int],
    accent_rgb: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a hyper-realistic circular basketball/sunburst/crest sprite + soft alpha."""
    r = max(4, int(radius))
    pad = max(3, int(round(r * 0.45)))
    sz = 2 * (r + pad) + 1
    cx = cy = r + pad
    patch = np.zeros((sz, sz, 3), dtype=np.uint8)
    mask = np.zeros((sz, sz), dtype=np.float32)

    # Slight elliptical foreshortening from jersey curvature / body angle
    ax = max(3, int(round(r * rng.uniform(0.85, 1.12))))
    ay = max(3, int(round(r * rng.uniform(0.88, 1.12))))
    ang = float(rng.uniform(-22.0, 22.0))

    if style == 0:
        # Style 0: Phoenix Suns-style orange basketball sunburst (rays + round orange ball + dark seams!)
        n_rays = int(rng.integers(7, 13))
        for k in range(n_rays):
            th = (2.0 * math.pi * k / n_rays) + float(rng.uniform(-0.15, 0.15))
            r_out = int(round(r * rng.uniform(1.22, 1.48)))
            pt1 = (int(round(cx + r_out * math.cos(th))), int(round(cy + r_out * math.sin(th))))
            pt2 = (int(round(cx + (r * 0.55) * math.cos(th + 0.25))), int(round(cy + (r * 0.55) * math.sin(th + 0.25))))
            pt3 = (int(round(cx + (r * 0.55) * math.cos(th - 0.25))), int(round(cy + (r * 0.55) * math.sin(th - 0.25))))
            pts = np.array([pt1, pt2, pt3], dtype=np.int32)
            cv2.fillConvexPoly(patch, pts, accent_rgb, cv2.LINE_AA)
            cv2.fillConvexPoly(mask, pts, 0.85, cv2.LINE_AA)
        cv2.ellipse(patch, (cx, cy), (ax, ay), ang, 0, 360, base_rgb, -1, cv2.LINE_AA)
        cv2.ellipse(mask, (cx, cy), (ax, ay), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
        # Basketball seam lines across the orange circle
        seam_col = (28, 22, 24)
        cv2.line(patch, (cx - ax + 1, cy), (cx + ax - 1, cy), seam_col, 1, cv2.LINE_AA)
        cv2.ellipse(patch, (cx, cy), (max(2, ax // 2), ay), ang, 0, 360, seam_col, 1, cv2.LINE_AA)
    elif style == 1:
        # Style 1: 3D-shaded orange basketball / round orange emblem with highlight & seams
        cv2.ellipse(patch, (cx, cy), (ax, ay), ang, 0, 360, base_rgb, -1, cv2.LINE_AA)
        cv2.ellipse(mask, (cx, cy), (ax, ay), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
        # Directional shading + specular highlight
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
        dx = (xx - (cx - 0.28 * r)) / max(1.0, float(r))
        dy = (yy - (cy - 0.28 * r)) / max(1.0, float(r))
        shade = np.clip(1.18 - 0.38 * np.sqrt(dx * dx + dy * dy), 0.58, 1.25)
        patch = np.clip(patch.astype(np.float32) * shade[..., None], 0.0, 255.0).astype(np.uint8)
        seam_col = (35, 22, 18)
        cv2.line(patch, (cx - ax + 1, cy), (cx + ax - 1, cy), seam_col, 1, cv2.LINE_AA)
        cv2.line(patch, (cx, cy - ay + 1), (cx, cy + ay - 1), seam_col, 1, cv2.LINE_AA)
    elif style == 2:
        # Style 2: Ringed orange/gold crest with contrasting band/letters (Knicks/Hawks/Warriors)
        cv2.ellipse(patch, (cx, cy), (ax, ay), ang, 0, 360, base_rgb, -1, cv2.LINE_AA)
        cv2.ellipse(mask, (cx, cy), (ax, ay), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
        cv2.ellipse(patch, (cx, cy), (ax, ay), ang, 0, 360, accent_rgb, max(1, r // 5), cv2.LINE_AA)
        band_h = max(1, ay // 3)
        cv2.rectangle(patch, (cx - ax, cy - band_h), (cx + ax, cy + band_h), accent_rgb, -1)
    else:
        # Style 3: Warm tan/brown smooth circular blob (skin shoulder / bald head / leather decal)
        cv2.ellipse(patch, (cx, cy), (ax, ay), ang, 0, 360, base_rgb, -1, cv2.LINE_AA)
        cv2.ellipse(mask, (cx, cy), (ax, ay), ang, 0, 360, 0.92, -1, cv2.LINE_AA)

    # Match real broadcast lens/H.264 softness
    k_blur = 3 if r <= 9 else 5
    sig = float(rng.uniform(0.55, 1.15))
    patch = cv2.GaussianBlur(patch, (k_blur, k_blur), sig)
    mask = cv2.GaussianBlur(mask, (k_blur, k_blur), sig) * float(rng.uniform(0.76, 0.96))
    return patch, mask


def _sample_orange_palette(rng: np.random.Generator, style: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Sample realistic RGB basketball-orange / Suns-orange / gold / warm-brown colors."""
    if style == 3:
        # Warm skin / tan / terracotta
        r = int(rng.integers(145, 215))
        g = int(rng.integers(85, min(r - 18, 150)))
        b = int(rng.integers(45, min(g - 10, 105)))
        return (r, g, b), (min(255, r + 25), min(255, g + 25), min(255, b + 15))
    # Basketball / Suns sunburst orange-red / burnt orange / amber-gold
    mode = int(rng.integers(0, 3))
    if mode == 0:
        # Bright Phoenix Suns orange + gold rays
        base = (int(rng.integers(205, 248)), int(rng.integers(88, 138)), int(rng.integers(22, 58)))
        acc = (int(rng.integers(230, 255)), int(rng.integers(155, 215)), int(rng.integers(35, 85)))
    elif mode == 1:
        # Classic dark basketball leather orange-brown
        base = (int(rng.integers(158, 215)), int(rng.integers(72, 112)), int(rng.integers(24, 54)))
        acc = (int(rng.integers(210, 245)), int(rng.integers(140, 185)), int(rng.integers(60, 105)))
    else:
        # Vivid Knicks/Thunder/Hawks orange + white/navy trim
        base = (int(rng.integers(215, 250)), int(rng.integers(95, 145)), int(rng.integers(20, 60)))
        acc = (238, 240, 244) if rng.random() < 0.6 else (28, 42, 95)
    return base, acc


def inject_hard_negatives_triplet(
    imgs: list[np.ndarray],
    det_xyxy: np.ndarray,
    det_lbl: np.ndarray,
    det_hb: np.ndarray | None,
    ball_uv: np.ndarray,
    ball_vc: int,
    *,
    chest_logo_prob: float = 0.80,
    arena_distractor_prob: float = 0.65,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mutate ``imgs`` ([t-2, t-1, t0], each HxWx3 uint8 RGB) in-place with realistic hard negatives.

    Returns:
        hn_xy:    ``(MAX_HN_POINTS, 2)`` float32 normalized distractor centers at ``t0``.
        hn_valid: ``(MAX_HN_POINTS,)`` bool mask of active hard-negative points.
    """
    if rng is None:
        rng = np.random.default_rng()
    h, w = imgs[2].shape[:2]
    hn_xy = np.zeros((MAX_HN_POINTS, 2), dtype=np.float32)
    hn_valid = np.zeros((MAX_HN_POINTS,), dtype=bool)
    n_hn = 0

    has_gt_ball = (ball_vc > 0) and (0.0 <= ball_uv[0] <= w) and (0.0 <= ball_uv[1] <= h)

    def _safe_from_ball(cx: float, cy: float, min_dist: float) -> bool:
        if not has_gt_ball:
            return True
        return math.hypot(cx - float(ball_uv[0]), cy - float(ball_uv[1])) >= min_dist

    # 1. Adversarial team chest logos on non-holder players (moving smoothly across [t-2, t-1, t0]!)
    #    Half the time, crop the ACTUAL 3D Blender-rendered basketball from the frame itself (zero domain gap!)
    #    and optionally add Suns sunburst rays so the model MUST use player-hand/posture context, not texture shortcuts!
    real_ball_sprite = None
    real_ball_mask = None
    if has_gt_ball and ball_vc in (1, 2):
        # Find GT ball box radius (fallback 7px at 640x384)
        b_rad = 7
        for i in range(len(det_lbl)):
            if int(det_lbl[i]) == 3:
                bw_b = float(det_xyxy[i, 2] - det_xyxy[i, 0])
                bh_b = float(det_xyxy[i, 3] - det_xyxy[i, 1])
                b_rad = int(round(np.clip(0.5 * max(bw_b, bh_b), 5.0, 12.0)))
                break
        bx_i, by_i = int(round(float(ball_uv[0]))), int(round(float(ball_uv[1])))
        if bx_i - b_rad >= 1 and bx_i + b_rad < w - 1 and by_i - b_rad >= 1 and by_i + b_rad < h - 1:
            crop = imgs[2][by_i - b_rad : by_i + b_rad + 1, bx_i - b_rad : bx_i + b_rad + 1].copy()
            sz_b = crop.shape[0]
            cm = np.zeros((sz_b, sz_b), dtype=np.float32)
            cv2.circle(cm, (sz_b // 2, sz_b // 2), max(3, b_rad - 1), 1.0, -1, cv2.LINE_AA)
            cm = cv2.GaussianBlur(cm, (3, 3), 0.7) * float(rng.uniform(0.82, 0.96))
            real_ball_sprite, real_ball_mask = crop, cm

    if rng.random() < chest_logo_prob and len(det_lbl) > 0:
        player_idxs = [i for i in range(len(det_lbl)) if int(det_lbl[i]) == 0]
        if player_idxs:
            # Prefer non-holders (so logo-wearing defenders get explicit negative holder supervision too!)
            non_holders = [i for i in player_idxs if det_hb is None or i >= len(det_hb) or det_hb[i] < 0.5]
            pool = non_holders if len(non_holders) >= 2 else player_idxs
            rng.shuffle(pool)
            n_pick = min(len(pool), int(rng.integers(2, 6)))
            chosen_players = pool[:n_pick]

            # 55% real 3D Blender basketball crop-paste onto chest (zero domain gap!), 45% Suns sunburst/crest!
            use_real_crop = (real_ball_sprite is not None) and (rng.random() < 0.55)
            team_style = int(rng.choice([0, 0, 1, 1, 2, 3]))
            base_rgb, acc_rgb = _sample_orange_palette(rng, team_style)

            for pi in chosen_players:
                x1, y1, x2, y2 = det_xyxy[pi]
                bw, bh = float(x2 - x1), float(y2 - y1)
                if bw < 14.0 or bh < 30.0:
                    continue
                if team_style == 3 and not use_real_crop:
                    cx0 = float(x1 + bw * rng.uniform(0.32, 0.68))
                    cy0 = float(y1 + bh * rng.uniform(0.14, 0.30))
                    rad = int(round(np.clip(bw * rng.uniform(0.12, 0.20), 4.0, 9.0)))
                else:
                    cx0 = float(x1 + bw * rng.uniform(0.36, 0.64))
                    cy0 = float(y1 + bh * rng.uniform(0.24, 0.38))
                    rad = int(round(np.clip(bw * rng.uniform(0.13, 0.21), 4.0, 9.0)))

                if not _safe_from_ball(cx0, cy0, max(20.0, rad * 2.2)):
                    continue

                if use_real_crop:
                    tgt_sz = max(9, 2 * rad + 1)
                    sprite = cv2.resize(real_ball_sprite, (tgt_sz, tgt_sz), interpolation=cv2.INTER_LINEAR)
                    mask = cv2.resize(real_ball_mask, (tgt_sz, tgt_sz), interpolation=cv2.INTER_LINEAR)
                else:
                    sprite, mask = _render_logo_sprite(rng, rad, team_style, base_rgb, acc_rgb)
                half_s = sprite.shape[0] // 2
                # Estimate real player torso motion across [t-2, t-1, t0] via fast tiny-window template match!
                # Fallback to smooth realistic running velocity if patch is flat/out-of-bounds.
                vx = float(rng.uniform(-4.5, 4.5))
                vy = float(rng.uniform(-1.5, 1.5))
                tx0 = int(max(4, min(w - 12, cx0 - 8)))
                ty0 = int(max(4, min(h - 12, cy0 - 8)))
                tx1, ty1 = tx0 + 16, ty0 + 16
                if tx1 <= w and ty1 <= h:
                    tpl = imgs[2][ty0:ty1, tx0:tx1]
                    sx0, sy0 = max(0, tx0 - 8), max(0, ty0 - 6)
                    sx1, sy1 = min(w, tx1 + 8), min(h, ty1 + 6)
                    if (sx1 - sx0) >= 18 and (sy1 - sy0) >= 18:
                        res = cv2.matchTemplate(imgs[1][sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
                        _, max_v, _, max_loc = cv2.minMaxLoc(res)
                        if max_v > 0.55:
                            vx = float(tx0 - (sx0 + max_loc[0]))
                            vy = float(ty0 - (sy0 + max_loc[1]))

                # Paste consistently across t-2, t-1, t0!
                for k_f, dt in ((2, 0.0), (1, -1.0), (0, -2.0)):
                    px = int(round(cx0 + vx * dt)) - half_s
                    py = int(round(cy0 + vy * dt)) - half_s
                    _blend_patch(imgs[k_f], sprite, mask, px, py)

                if n_hn < MAX_HN_POINTS:
                    hn_xy[n_hn, 0] = np.clip(cx0 / float(w), 0.0, 1.0)
                    hn_xy[n_hn, 1] = np.clip(cy0 / float(h), 0.0, 1.0)
                    hn_valid[n_hn] = True
                    n_hn += 1

    # 2. Arena stands / ad-board / center-court / scorebug orange ball-sized distractors
    if rng.random() < arena_distractor_prob:
        n_dist = int(rng.integers(2, 6))
        pan_x = float(rng.uniform(-2.5, 2.5))
        pan_y = float(rng.uniform(-0.8, 0.8))
        for _ in range(n_dist):
            zone = int(rng.integers(0, 3))
            if zone == 0:
                # Upper crowd / far stands / ad-board (exact failure mode of (812,205) & (857,155)!)
                cx0 = float(rng.uniform(0.06 * w, 0.94 * w))
                cy0 = float(rng.uniform(0.06 * h, 0.34 * h))
                rad = int(rng.integers(4, 9))
            elif zone == 1:
                # Scorebug / foreground crowd orange circle
                cx0 = float(rng.uniform(0.08 * w, 0.92 * w))
                cy0 = float(rng.uniform(0.76 * h, 0.94 * h))
                rad = int(rng.integers(4, 10))
            else:
                # Court floor / midcourt logo orange circle
                cx0 = float(rng.uniform(0.15 * w, 0.85 * w))
                cy0 = float(rng.uniform(0.36 * h, 0.72 * h))
                rad = int(rng.integers(4, 9))

            if not _safe_from_ball(cx0, cy0, max(24.0, rad * 2.5)):
                continue

            st = int(rng.choice([0, 1, 2, 3]))
            base_rgb, acc_rgb = _sample_orange_palette(rng, st)
            sprite, mask = _render_logo_sprite(rng, rad, st, base_rgb, acc_rgb)
            half_s = sprite.shape[0] // 2
            for k_f, dt in ((2, 0.0), (1, -1.0), (0, -2.0)):
                px = int(round(cx0 + pan_x * dt)) - half_s
                py = int(round(cy0 + pan_y * dt)) - half_s
                _blend_patch(imgs[k_f], sprite, mask, px, py)

            if n_hn < MAX_HN_POINTS:
                hn_xy[n_hn, 0] = np.clip(cx0 / float(w), 0.0, 1.0)
                hn_xy[n_hn, 1] = np.clip(cy0 / float(h), 0.0, 1.0)
                hn_valid[n_hn] = True
                n_hn += 1

    return hn_xy, hn_valid
