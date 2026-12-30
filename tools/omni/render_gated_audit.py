"""Render JPG prediction visualizations for Sim2Rim-Omni v8 WITH live webgpu_backend.js gating.

Faithfully mirrors `_runOmniFrame` + `_liftOmniBall3D` from `tools/court_kp/viewer/webgpu_backend.js`:
  1. Court-boundary & `likelyStands` rejection (Z=0 floor plane + 3D ray-plane + foreground scorebug/crowd check)
  2. Static-rim rejection using both `det_rim` and 57-kp rim centers (idx 29 & 52)
  3. Multi-Hypothesis Tracking (Top-5 `ball_topk` + `det_ball`) + cross-head consensus (`DET + TMP`)
  4. 3D ballistic parabola kinematic continuity (`HELD` handler velocity vs `IN_FLIGHT` gravity arc)
  5. Multi-frame confirmation for distant transitions + sticky occluded possession carry

Outputs high-resolution contact-sheet JPGs (full frame + 3x zoom crop) to `out/omni_v8/gated_viz/`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from tools.court_kp.calibration import solve_camera_3d

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# NBA court constants (matching LEAGUE_SPECS.nba in webgpu_backend.js)
NBA_SPEC = {
    "length": 28.6512,
    "width": 15.24,
    "rimHeight": 3.048,
    "basketDist": 1.6002,
}


def preprocess_frame(bgr: np.ndarray, out_w: int = 640, out_h: int = 384) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x[None, ...].astype(np.float32)


def project_h(Hinv: np.ndarray, u: float, v: float) -> tuple[float, float]:
    w = Hinv[2, 0] * u + Hinv[2, 1] * v + Hinv[2, 2]
    if abs(w) < 1e-9:
        return (float("nan"), float("nan"))
    x = (Hinv[0, 0] * u + Hinv[0, 1] * v + Hinv[0, 2]) / w
    y = (Hinv[1, 0] * u + Hinv[1, 1] * v + Hinv[1, 2]) / w
    return (float(x), float(y))


def undistort_pixel(u: float, v: float, cx: float, cy: float, inv_half_w: float, kappa: float) -> tuple[float, float]:
    if abs(kappa) < 1e-6:
        return (u, v)
    dx = (u - cx) * inv_half_w
    dy = (v - cy) * inv_half_w
    r2 = dx * dx + dy * dy
    scale = 1.0 / max(0.5, 1.0 + kappa * r2)
    return (cx + (u - cx) * scale, cy + (v - cy) * scale)


def project_ray_to_z(cal, u_und: float, v_und: float, z_plane: float, Hinv: np.ndarray | None) -> tuple[float, float, float] | None:
    if cal is not None and cal.K is not None and cal.R is not None and cal.t is not None and z_plane > 1e-3:
        K, R, t = cal.K, cal.R, cal.t.reshape(3)
        f = float(K[0, 0])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        cam_pos = -R.T @ t
        ray_c = np.array([(u_und - cx) / f, (v_und - cy) / f, 1.0], dtype=np.float64)
        ray_w = R.T @ ray_c
        if ray_w[2] < -1e-4:
            lam = (z_plane - cam_pos[2]) / ray_w[2]
            if 0.5 < lam < 90.0:
                p = cam_pos + lam * ray_w
                return (float(p[0]), float(p[1]), float(z_plane))
    if Hinv is not None:
        gx, gy = project_h(Hinv, u_und, v_und)
        if math.isfinite(gx) and math.isfinite(gy):
            return (gx, gy, z_plane)
    return None


def expected_person_height_px(cal, wx: float, wy: float, height_m: float = 1.96) -> float | None:
    if cal is None or cal.K is None or cal.R is None or cal.t is None:
        return None
    f = float(cal.K[0, 0])
    R, t = cal.R, cal.t.reshape(3)
    y0 = R[1, 0] * wx + R[1, 1] * wy + t[1]
    z0 = R[2, 0] * wx + R[2, 1] * wy + t[2]
    y1 = y0 + R[1, 2] * height_m
    z1 = z0 + R[2, 2] * height_m
    if z0 < 1.0 or z1 < 1.0:
        return None
    px_h = abs(f * (y0 / z0 - y1 / z1))
    return float(px_h) if (math.isfinite(px_h) and px_h > 10.0) else None


def ball_orange_score(color_rgb: np.ndarray, bu: float, bv: float, eff_w: int, eff_h: int) -> float:
    ch, cw = color_rgb.shape[:2]
    cx = int(round((bu / eff_w) * cw))
    cy = int(round((bv / eff_h) * ch))
    rad = 3
    x0, x1 = max(0, cx - rad), min(cw - 1, cx + rad)
    y0, y1 = max(0, cy - rad), min(ch - 1, cy + rad)
    patch = color_rgb[y0 : y1 + 1, x0 : x1 + 1]
    if patch.size == 0:
        return 0.0
    r = patch[..., 0].astype(np.int32)
    g = patch[..., 1].astype(np.int32)
    b = patch[..., 2].astype(np.int32)
    mask = (r > 88) & (r < 235) & ((r - g) > 18) & ((g - b) > 10) & ((r - b) > 36) & (g < 170)
    return float(mask.mean())


def extract_uniform_lab(color_rgb: np.ndarray, box: tuple[float, float, float, float], eff_w: int, eff_h: int) -> np.ndarray:
    ch, cw = color_rgb.shape[:2]
    x1, y1, x2, y2 = box
    bx0 = (x1 / eff_w) * cw
    by0 = (y1 / eff_h) * ch
    bx1 = (x2 / eff_w) * cw
    by1 = (y2 / eff_h) * ch
    bw, bh = max(2.0, bx1 - bx0), max(4.0, by1 - by0)
    ux0 = max(0, int(math.floor(bx0 + bw * 0.25)))
    ux1 = min(cw - 1, int(math.ceil(bx0 + bw * 0.75)))
    uy0 = max(0, int(math.floor(by0 + bh * 0.18)))
    uy1 = min(ch - 1, int(math.ceil(by0 + bh * 0.50)))
    patch = color_rgb[uy0 : uy1 + 1, ux0 : ux1 + 1]
    if patch.size == 0:
        return np.array([50.0, 0.0, 0.0], dtype=np.float32)
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Scale OpenCV Lab (0..255, 0..255, 0..255) to CIE Lab (L:0..100, a:-128..127, b:-128..127)
    L = lab[..., 0] * (100.0 / 255.0)
    A = lab[..., 1] - 128.0
    B = lab[..., 2] - 128.0
    return np.array([float(np.median(L)), float(np.median(A)), float(np.median(B))], dtype=np.float32)


def lab_dist(a: np.ndarray, b: np.ndarray) -> float:
    return math.sqrt(
        1.5 * float(a[0] - b[0]) ** 2
        + 1.8 * float(a[1] - b[1]) ** 2
        + 1.8 * float(a[2] - b[2]) ** 2
    )


@dataclass
class GatedBallTracker:
    """Exact Python mirror of WebGpuCourtBackend._liftOmniBall3D."""

    omni_ball_track: dict | None = None
    omni_ball_smooth: dict | None = None
    omni_ball_pending: dict | None = None
    omni_ball_static_since: dict | None = None
    det_conf_player: float = 0.48
    det_conf_ref: float = 0.55
    det_nms_iou: float = 0.54
    det_containment: float = 0.80
    det_min_foot_dist_m: float = 0.28

    def reset(self):
        self.omni_ball_track = None
        self.omni_ball_smooth = None
        self.omni_ball_pending = None
        self.omni_ball_static_since = None

    def parse_players_and_rims(
        self,
        det_boxes: np.ndarray,
        det_scores: np.ndarray,
        det_holder: np.ndarray,
        kp57: np.ndarray,
        kp57_sc: np.ndarray,
        cal,
        Hinv: np.ndarray | None,
        color_rgb: np.ndarray,
        eff_w: int,
        eff_h: int,
        kappa: float = 0.0,
    ):
        half_l = NBA_SPEC["length"] / 2.0
        half_w = NBA_SPEC["width"] / 2.0
        cx_eff, cy_eff, inv_half_w = eff_w * 0.5, eff_h * 0.5, 2.0 / max(1, eff_w)
        rim_boxes = []
        det_ball_cands = []
        cands = []

        # Seed rimBoxes with 57-kp rim centers (29=left rim, 52=right rim)
        for rk in (29, 52):
            ru, rv, rsc = float(kp57[rk, 0]), float(kp57[rk, 1]), float(kp57_sc[rk])
            if math.isfinite(ru) and math.isfinite(rv) and rsc >= 0.35:
                rim_boxes.append({"cx": ru, "cy": rv, "sc": rsc, "src": f"kp{rk}"})

        for q in range(64):
            s0, s1, s2, s3 = [float(v) for v in det_scores[q]]
            bcx, bcy, bw, bh = (
                float(det_boxes[q, 0]) * eff_w,
                float(det_boxes[q, 1]) * eff_h,
                float(det_boxes[q, 2]) * eff_w,
                float(det_boxes[q, 3]) * eff_h,
            )
            x1, y1 = max(0.0, bcx - bw * 0.5), max(0.0, bcy - bh * 0.5)
            x2, y2 = min(float(eff_w), bcx + bw * 0.5), min(float(eff_h), bcy + bh * 0.5)

            if s2 >= 0.45 and s2 >= max(s0, s1, s3):
                rim_boxes.append({"cx": bcx, "cy": bcy, "sc": s2, "src": "det_rim"})
                continue
            if s3 >= 0.16 and s3 >= max(s0, s1, s2):
                det_ball_cands.append({"u": bcx, "v": bcy, "sc": s3})
                continue

            if Hinv is None:
                continue
            if bh < eff_h * 0.055 or bh > eff_h * 0.54 or bw < eff_w * 0.012 or (bw / max(1.0, bh)) > 1.15:
                continue
            if y2 > eff_h * 0.92:
                continue
            foot_u, foot_v = (x1 + x2) * 0.5, y2
            u_und, v_und = undistort_pixel(foot_u, foot_v, cx_eff, cy_eff, inv_half_w, kappa)
            wx, wy = project_h(Hinv, u_und, v_und)
            if not (math.isfinite(wx) and math.isfinite(wy)):
                continue

            is_ref = s1 >= self.det_conf_ref and s1 >= s0 * 0.80
            if is_ref:
                cls, sc = 1, max(s1, s0 * 0.85)
            elif s0 >= self.det_conf_player:
                cls, sc = 0, s0
            else:
                continue

            if (x1 <= 4 or x2 >= eff_w - 4) and sc < 0.78:
                continue
            pad_l = 0.95 if cls == 1 else 0.35
            pad_w = 0.65 if cls == 1 else 0.16
            if abs(wx) > half_l + pad_l or abs(wy) > half_w + pad_w:
                continue
            if wy < -(half_w - 0.55) and y2 > eff_h * 0.76:
                continue
            exp_h = expected_person_height_px(cal, wx, wy, 1.84 if cls == 1 else 1.96)
            if exp_h is not None and (bh < exp_h * 0.52 or bh > exp_h * 1.48):
                continue
            holder_conf = (s0 * float(det_holder[q])) if cls == 0 else 0.0
            uniform_lab = extract_uniform_lab(color_rgb, (x1, y1, x2, y2), eff_w, eff_h) if cls == 0 else None
            cands.append({
                "cls": cls, "sc": sc, "holderConf": holder_conf,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "wx": wx, "wy": wy, "uniform_lab": uniform_lab,
            })

        # Color-Aware NMS (matching webgpu_backend.js lines 3224-3266)
        cands.sort(key=lambda c: c["sc"], reverse=True)
        players = []
        n_pl, n_ref = 0, 0
        for c in cands:
            if c["cls"] == 0 and n_pl >= 14:
                continue
            if c["cls"] == 1 and n_ref >= 3:
                continue
            area_c = max(1.0, (c["x2"] - c["x1"]) * (c["y2"] - c["y1"]))
            dup = False
            for p in players:
                pb = p["local"]
                ix1, iy1 = max(pb[0], c["x1"]), max(pb[1], c["y1"])
                ix2, iy2 = min(pb[2], c["x2"]), min(pb[3], c["y2"])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_p = max(1.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                iou = inter / max(1.0, area_p + area_c - inter)
                cont = inter / min(area_p, area_c)
                d3 = math.hypot(p["x"] - c["wx"], p["y"] - c["wy"])
                diff_jersey = (
                    c["cls"] == 0 and p["role"] != "referee"
                    and c["uniform_lab"] is not None and p["uniform_lab"] is not None
                    and lab_dist(c["uniform_lab"], p["uniform_lab"]) > 26.0
                )
                iou_lim = 0.64 if diff_jersey else self.det_nms_iou
                d3_lim = 0.24 if diff_jersey else self.det_min_foot_dist_m
                if iou > iou_lim or cont > self.det_containment or d3 < d3_lim:
                    dup = True
                    break
            if dup:
                continue
            players.append({
                "x": c["wx"], "y": c["wy"],
                "height_m": 1.84 if c["cls"] == 1 else 1.98,
                "role": "referee" if c["cls"] == 1 else "player",
                "team": -1 if c["cls"] == 1 else 0,
                "holderConf": c["holderConf"],
                "isBallHolder": False,
                "local": (c["x1"], c["y1"], c["x2"], c["y2"]),
                "uniform_lab": c["uniform_lab"],
                "conf": c["sc"],
            })
            if c["cls"] == 1:
                n_ref += 1
            else:
                n_pl += 1

        # Cap to top 10 players + 3 refs
        pl_only = [p for p in players if p["role"] == "player"][:10]
        ref_only = [p for p in players if p["role"] == "referee"][:3]
        return pl_only + ref_only, rim_boxes, det_ball_cands

    def lift_ball_3d(
        self,
        bxy: np.ndarray,
        bvp: np.ndarray,
        det_ball_cands: list[dict],
        players: list[dict],
        rim_boxes: list[dict],
        cal,
        Hinv: np.ndarray | None,
        eff_w: int,
        eff_h: int,
        kappa: float,
        color_rgb: np.ndarray,
        ball_topk: np.ndarray | None,
        now_ms: float,
    ) -> dict:
        half_l = NBA_SPEC["length"] / 2.0
        half_w = NBA_SPEC["width"] / 2.0
        cx_eff, cy_eff, inv_half_w = eff_w * 0.5, eff_h * 0.5, 2.0 / max(1, eff_w)
        p_clear_blur = float(bvp[1]) + float(bvp[2])
        p_occ = float(bvp[3])
        p_present = max(0.0, 1.0 - float(bvp[0]))
        active_players = [p for p in players if p["role"] != "referee"]
        for p in players:
            p["isBallHolder"] = False
        prev = self.omni_ball_track

        raw_tmp_u = float(bxy[0]) * eff_w
        raw_tmp_v = float(bxy[1]) * eff_h
        diag = {
            "raw_tmp_uv": (raw_tmp_u, raw_tmp_v),
            "p_clear_blur": p_clear_blur,
            "p_occ": p_occ,
            "p_present": p_present,
            "reject_reasons": [],
            "raw_cands_n": 0,
            "kept_cands_n": 0,
            "topk_uvp": [],
        }

        def lift_candidate(bu: float, bv: float, conf: float, src: str, is_occ: bool = False, low_conf: bool = False):
            org = ball_orange_score(color_rgb, bu, bv, eff_w, eff_h)
            # 1. Player torso/hands snap
            rising_shot = bool(prev and not prev["possessed"]) or bool(prev and prev.get("u") is not None and (prev["v"] - bv) > 28.0)
            best_h, best_hd = None, float("inf")
            for pl in active_players:
                px1, py1, px2, py2 = pl["local"]
                pw, ph = px2 - px1, py2 - py1
                if px1 - pw * 0.42 <= bu <= px2 + pw * 0.42 and py1 - ph * 0.22 <= bv <= py2 + 8.0:
                    above_head = bv < py1 + ph * 0.05
                    d_prev = math.hypot(pl["x"] - prev["x"], pl["y"] - prev["y"]) if prev else 99.0
                    if above_head and pl["holderConf"] < 0.18 and d_prev > 2.2:
                        continue
                    if rising_shot and d_prev > 2.0 and pl["holderConf"] < 0.28:
                        continue
                    d = math.hypot(bu - (px1 + px2) * 0.5, bv - (py1 + ph * 0.42))
                    if d < best_hd:
                        best_hd = d
                        best_h = pl
            if best_h is not None:
                px1, py1, px2, py2 = best_h["local"]
                pw = max(8.0, px2 - px1)
                rel_h = (py2 - bv) / max(12.0, py2 - py1)
                in_head_zone = (0.80 <= rel_h <= 1.02) and (abs(bu - (px1 + px2) * 0.5) <= pw * 0.32)
                z = max(0.20, min(3.4, rel_h * best_h["height_m"]))
                return {
                    "x": best_h["x"], "y": best_h["y"], "z": z, "u": bu, "v": bv,
                    "conf": conf, "src": src, "occluded": is_occ, "holder": best_h,
                    "nearObj": True, "likelyStands": False, "nearRim": False,
                    "inHeadZone": in_head_zone, "highArc": False,
                    "lowConf": low_conf, "org": org,
                }

            # 2. Rim proximity
            u_und, v_und = undistort_pixel(bu, bv, cx_eff, cy_eff, inv_half_w, kappa)
            for rb in rim_boxes:
                if math.hypot(bu - rb["cx"], bv - rb["cy"]) < eff_w * 0.055:
                    p_rim = project_ray_to_z(cal, u_und, v_und, NBA_SPEC["rimHeight"], Hinv)
                    if p_rim is not None:
                        rx = (half_l - NBA_SPEC["basketDist"]) if p_rim[0] >= 0 else -(half_l - NBA_SPEC["basketDist"])
                        return {
                            "x": rx, "y": 0.0, "z": NBA_SPEC["rimHeight"] + 0.20, "u": bu, "v": bv,
                            "conf": conf, "src": src, "occluded": is_occ, "holder": None,
                            "nearObj": True, "likelyStands": False, "nearRim": True,
                            "inHeadZone": False, "highArc": False,
                            "lowConf": low_conf, "org": org,
                        }

            # 3. 3D ray-plane + Z=0 court-plane stands check (with z=4.2m high-arc shot rescue)
            z_est = max(1.2, min(4.2, prev["z"])) if (prev and not prev["possessed"]) else 2.15
            p3 = project_ray_to_z(cal, u_und, v_und, z_est, Hinv)
            high_arc = False
            if p3 is None or abs(p3[0]) > half_l + 0.65 or abs(p3[1]) > half_w + 0.60:
                if bv < eff_h * 0.45:
                    p_arc = project_ray_to_z(cal, u_und, v_und, 4.2, Hinv)
                    if p_arc is not None and abs(p_arc[0]) <= half_l + 0.55 and abs(p_arc[1]) <= half_w + 0.55:
                        p3 = p_arc
                        high_arc = True
                    else:
                        if src == "tmp_full":
                            diag["reject_reasons"].append("OOB-3D")
                        return None
                else:
                    if src == "tmp_full":
                        diag["reject_reasons"].append("OOB-3D")
                    return None
            wx, wy, wz = p3
            if bv > eff_h * 0.83 and wy < -(half_w - 0.55):
                if src == "tmp_full":
                    diag["reject_reasons"].append("SCOREBUG/CROWD")
                return None
            fx, fy = project_h(Hinv, u_und, v_und) if Hinv is not None else (float("nan"), float("nan"))
            likely_stands = (
                high_arc or not math.isfinite(fx) or not math.isfinite(fy)
                or abs(fx) > half_l + 0.55 or abs(fy) > half_w + 0.55
            )
            return {
                "x": wx, "y": wy, "z": wz, "u": bu, "v": bv,
                "conf": conf, "src": src, "occluded": is_occ, "holder": None,
                "nearObj": False, "likelyStands": likely_stands, "nearRim": False,
                "inHeadZone": False, "highArc": high_arc,
                "lowConf": low_conf, "org": org,
            }

        raw_cands = []
        if p_clear_blur >= 0.38:
            c = lift_candidate(raw_tmp_u, raw_tmp_v, p_clear_blur, "tmp_full", False, False)
            if c is not None:
                raw_cands.append(c)
        elif p_present >= 0.52 and p_occ >= 0.25:
            c = lift_candidate(raw_tmp_u, raw_tmp_v, p_present * 0.85, "tmp_occ", True, False)
            if c is not None and c["nearObj"]:
                raw_cands.append(c)

        # Top-5 local heatmap peaks
        if ball_topk is not None:
            tk = ball_topk.reshape(-1, 3)
            for ki in range(tk.shape[0]):
                px, py, pp = float(tk[ki, 0]), float(tk[ki, 1]), float(tk[ki, 2])
                if not math.isfinite(pp) or pp < 0.10:
                    continue
                pu, pv = px * eff_w, py * eff_h
                diag["topk_uvp"].append((pu, pv, pp))
                if raw_cands and math.hypot(pu - raw_cands[0]["u"], pv - raw_cands[0]["v"]) < 18.0:
                    continue
                low_conf = pp < 0.28
                c = lift_candidate(pu, pv, min(0.95, pp), f"tmp_peak#{ki+1}", False, low_conf)
                if c is None:
                    continue
                if low_conf:
                    near_prev = prev is not None and (
                        math.hypot(c["x"] - prev["x"], c["y"] - prev["y"]) <= 2.4
                        or (prev.get("u") is not None and math.hypot(c["u"] - prev["u"], c["v"] - prev["v"]) <= 95.0)
                    )
                    on_holder = c["holder"] is not None and c["holder"]["holderConf"] >= 0.16
                    if not near_prev and not on_holder:
                        continue
                raw_cands.append(c)

        for db in det_ball_cands:
            low_conf = db["sc"] < 0.30
            c = lift_candidate(db["u"], db["v"], db["sc"], "det", False, low_conf)
            if c is None:
                continue
            if low_conf:
                if prev is None:
                    continue
                d3p = math.hypot(c["x"] - prev["x"], c["y"] - prev["y"])
                d2p = math.hypot(c["u"] - prev["u"], c["v"] - prev["v"]) if prev.get("u") is not None else 999.0
                if d3p > 2.0 and d2p > 85.0:
                    continue
            raw_cands.append(c)

        # Cross-head consensus (visible DET + visible TMP; tmp_occ never grants consensus!)
        def is_vis_tmp(x):
            return x["src"] != "det" and x["src"] != "tmp_occ"

        for c in raw_cands:
            c["hasConsensus"] = False
            c["detConf"] = c["conf"] if c["src"] == "det" else 0.0
            c["tmpConf"] = c["conf"] if is_vis_tmp(c) else 0.0
            for o in raw_cands:
                pair_ok = (c["src"] == "det" and is_vis_tmp(o)) or (is_vis_tmp(c) and o["src"] == "det")
                if o is not c and pair_ok and math.hypot(o["u"] - c["u"], o["v"] - c["v"]) < 55.0:
                    c["hasConsensus"] = True
                    if o["src"] == "det":
                        c["detConf"] = max(c["detConf"], o["conf"])
                    else:
                        c["tmpConf"] = max(c["tmpConf"], o["conf"])

        max_holder_on_court = max((p["holderConf"] for p in active_players), default=0.0)
        diag["raw_cands_n"] = len(raw_cands)

        cands = []
        for c in raw_cands:
            if c["holder"] is not None and c["inHeadZone"] and not c["hasConsensus"] and c["conf"] < 0.55:
                continue
            if c["likelyStands"] and not c["holder"] and not c["nearRim"]:
                strong_air_cons = c["hasConsensus"] and c["detConf"] >= 0.45 and c["tmpConf"] >= 0.70
                already_in_flight = bool(prev is not None and not prev["possessed"] and (c["hasConsensus"] or c["tmpConf"] >= 0.85))
                if not strong_air_cons and not already_in_flight:
                    if c["src"] == "tmp_full":
                        diag["reject_reasons"].append("STANDS")
                    continue
            if c["nearRim"]:
                if c["src"] == "det" and not c["hasConsensus"]:
                    continue
                shot_near_rim = prev is not None and (
                    math.hypot(prev["x"] - c["x"], prev["y"] - c["y"]) < 3.6
                    or (not prev["possessed"] and prev["z"] > 2.0)
                )
                if not shot_near_rim and max_holder_on_court >= 0.16:
                    if c["src"] == "tmp_full":
                        diag["reject_reasons"].append("STATIC-RIM")
                    continue
            cands.append(c)

        diag["kept_cands_n"] = len(cands)

        dt_sec = max(0.02, min(0.40, (now_ms - prev["lastSeenMs"]) / 1000.0)) if prev else 0.033
        lost_ms = (now_ms - prev["lastSeenMs"]) if prev else 9999.0
        max_phys_step = min(3.8, 1.5 + 20.0 * dt_sec) if lost_ms < 200.0 else (1.8 + 20.0 * dt_sec)

        pred_x, pred_y, pred_z = (prev["x"], prev["y"], prev["z"]) if prev else (0.0, 0.0, 1.5)
        if prev is not None:
            if prev["possessed"]:
                pred_x = prev["x"] + prev.get("holderVx", 0.0) * min(1.5, dt_sec * 30.0)
                pred_y = prev["y"] + prev.get("holderVy", 0.0) * min(1.5, dt_sec * 30.0)
                pred_z = prev["z"]
            else:
                pred_x = prev["x"] + prev.get("vx", 0.0) * dt_sec
                pred_y = prev["y"] + prev.get("vy", 0.0) * dt_sec
                pred_z = max(0.2, prev["z"] + prev.get("vz", 0.0) * dt_sec - 0.5 * 9.81 * dt_sec * dt_sec)

        chosen = None
        distant_cand = None
        if cands and Hinv is not None:
            best_score = -1e9
            best_dist_score = -1e9
            for c in cands:
                sc = c["conf"]
                if c["nearObj"]:
                    sc += 0.24
                if c["holder"] is not None:
                    sc += 0.28 * c["holder"]["holderConf"]
                if c["hasConsensus"]:
                    sc += 0.55
                if c["org"] >= 0.05:
                    sc += 0.14
                if prev is not None:
                    d3 = math.hypot(c["x"] - prev["x"], c["y"] - prev["y"])
                    d3_pred = math.hypot(c["x"] - pred_x, c["y"] - pred_y)
                    d2 = math.hypot(c["u"] - prev["u"], c["v"] - prev["v"]) if prev.get("u") is not None else 999.0
                    stale_or_occ_prev = lost_ms > 280.0 or bool(prev.get("occluded", False))
                    strong_jump_cons = c["hasConsensus"] and c["detConf"] >= 0.40 and c["tmpConf"] >= 0.50
                    weak_holder_jump = (
                        prev["possessed"] and not stale_or_occ_prev and c["holder"] is not None
                        and d3 > 2.2 and not strong_jump_cons
                    )
                    high_arc_cons = bool(c["highArc"] and c["hasConsensus"] and c["detConf"] >= 0.45 and c["tmpConf"] >= 0.80)
                    in_range = (not weak_holder_jump) and (min(d3, d3_pred) <= max_phys_step or d2 <= 75.0 or high_arc_cons)
                    if not in_range:
                        if c["src"] == "tmp_full":
                            diag["reject_reasons"].append(f"JUMP({d3:.1f}m)")
                        if c["lowConf"]:
                            continue
                        pen = -0.25 if (c["org"] < 0.01 and c["detConf"] < 0.62) else 0.0
                        if sc + pen > best_dist_score:
                            best_dist_score = sc + pen
                            distant_cand = c
                        continue
                    else:
                        sc += 0.45 * max(0.0, 1.0 - min(d3, d3_pred) / max(0.5, max_phys_step))
                        if not prev["possessed"] and abs(c["z"] - pred_z) < 0.9:
                            sc += 0.12
                if sc > best_score:
                    best_score = sc
                    chosen = c
            if chosen is not None and best_score < 0.34:
                chosen = None

        # Static background guard
        if chosen is not None and chosen["holder"] is None:
            st = self.omni_ball_static_since
            if st is not None and math.hypot(chosen["x"] - st["x"], chosen["y"] - st["y"]) < 0.55:
                if (now_ms - st["ts"]) > 900.0 and not chosen["hasConsensus"]:
                    diag["reject_reasons"].append("STATIC-BG")
                    chosen = None
            else:
                self.omni_ball_static_since = {"x": chosen["x"], "y": chosen["y"], "ts": now_ms}
        elif chosen is not None:
            self.omni_ball_static_since = None

        # Multi-frame confirmation for distant transitions
        if chosen is None and distant_cand is not None and distant_cand["conf"] >= 0.45:
            pend = self.omni_ball_pending
            strong_pair = distant_cand["detConf"] >= 0.62 and distant_cand["tmpConf"] >= 0.88
            if pend is not None and (now_ms - pend["ts"]) < 320.0 and math.hypot(distant_cand["x"] - pend["x"], distant_cand["y"] - pend["y"]) < 2.6:
                pend["hits"] += 1
                if strong_pair:
                    pend["strongHits"] += 1
                pend["x"], pend["y"], pend["z"], pend["ts"] = distant_cand["x"], distant_cand["y"], distant_cand["z"], now_ms
                span_ms = now_ms - pend["firstTs"]
                if lost_ms < 350.0:
                    need_hits = 6 if (distant_cand["org"] < 0.01 and distant_cand["detConf"] < 0.62) else 5
                    ok_confirm = (pend["strongHits"] >= 3 and span_ms >= 90.0) or (pend["hits"] >= need_hits and span_ms >= 150.0)
                else:
                    ok_confirm = (pend["strongHits"] >= 2) or (pend["hits"] >= 3 and span_ms >= 60.0)
                if ok_confirm:
                    chosen = distant_cand
                    self.omni_ball_pending = None
            else:
                self.omni_ball_pending = {
                    "x": distant_cand["x"], "y": distant_cand["y"], "z": distant_cand["z"],
                    "hits": 1, "strongHits": 1 if strong_pair else 0, "firstTs": now_ms, "ts": now_ms,
                }
        elif chosen is not None:
            self.omni_ball_pending = None

        # Fallback: sticky occluded possession carry or parabolic flight bridge
        if chosen is None:
            tr = self.omni_ball_track
            top_holder = None
            for pl in active_players:
                if pl["holderConf"] >= 0.45 and (top_holder is None or pl["holderConf"] > top_holder["holderConf"]):
                    top_holder = pl
            if tr is not None and Hinv is not None:
                tr["missed"] += 1
                lost_m = now_ms - tr["lastSeenMs"]
                step_dt = max(0.016, min(0.10, (now_ms - tr["lastUpdateMs"]) / 1000.0))
                tr["lastUpdateMs"] = now_ms
                if tr["possessed"] and lost_m <= 5000.0:
                    pred_hx = tr["holderX"] + tr.get("holderVx", 0.0)
                    pred_hy = tr["holderY"] + tr.get("holderVy", 0.0)
                    best_pl, best_s = None, 1.85
                    for pl in active_players:
                        d = math.hypot(pl["x"] - pred_hx, pl["y"] - pred_hy)
                        holder_bonus = -0.18 * pl["holderConf"]
                        if d < 1.85 and (d + holder_bonus) < best_s:
                            best_s = d + holder_bonus
                            best_pl = pl
                    if best_pl is not None:
                        tr["holderVx"] = max(-0.8, min(0.8, (best_pl["x"] - tr["holderX"]) * 0.45 + tr.get("holderVx", 0.0) * 0.55))
                        tr["holderVy"] = max(-0.8, min(0.8, (best_pl["y"] - tr["holderY"]) * 0.45 + tr.get("holderVy", 0.0) * 0.55))
                        tr["holderX"], tr["holderY"], tr["holderMiss"] = best_pl["x"], best_pl["y"], 0
                        tr["x"] = tr["x"] * 0.35 + best_pl["x"] * 0.65
                        tr["y"] = tr["y"] * 0.35 + best_pl["y"] * 0.65
                        tr["z"] = tr["z"] * 0.65 + 1.05 * 0.35
                        self.omni_ball_smooth = {"x": tr["x"], "y": tr["y"], "z": tr["z"]}
                        px1, py1, px2, py2 = best_pl["local"]
                        est_uv = ((px1 + px2) * 0.5, py1 + (py2 - py1) * 0.42)
                        tr["u"], tr["v"] = est_uv
                        best_pl["isBallHolder"] = True
                        return {
                            "ball": {"x": tr["x"], "y": tr["y"], "z": tr["z"], "uv": est_uv, "conf": max(0.28, p_present), "occluded": True, "mode": "CARRY (OCC-HOLDER)"},
                            "diag": diag,
                        }
                if not tr["possessed"] and lost_m <= 220.0:
                    tr["vz"] = max(-6.0, tr.get("vz", 0.0) - 9.81 * step_dt * 0.45)
                    tr["x"] = max(-half_l, min(half_l, tr["x"] + tr.get("vx", 0.0) * step_dt))
                    tr["y"] = max(-half_w, min(half_w, tr["y"] + tr.get("vy", 0.0) * step_dt))
                    tr["z"] = max(0.20, min(4.8, tr["z"] + tr["vz"] * step_dt))
                    tr["vx"] *= 0.90
                    tr["vy"] *= 0.90
                    # Project back to image via K, R, t for visualization
                    uv_proj = None
                    if cal is not None and cal.K is not None and cal.R is not None and cal.t is not None:
                        p_cam = cal.R @ np.array([tr["x"], tr["y"], tr["z"]]) + cal.t.reshape(3)
                        if p_cam[2] > 0.5:
                            uv_proj = (float(cal.K[0, 0] * p_cam[0] / p_cam[2] + cal.K[0, 2]), float(cal.K[1, 1] * p_cam[1] / p_cam[2] + cal.K[1, 2]))
                    return {
                        "ball": {"x": tr["x"], "y": tr["y"], "z": tr["z"], "uv": uv_proj, "conf": 0.25, "occluded": True, "mode": "FLIGHT (PARABOLA)"},
                        "diag": diag,
                    }
                if lost_m > 5000.0:
                    self.omni_ball_track = None
            elif top_holder is not None:
                px1, py1, px2, py2 = top_holder["local"]
                est_uv = ((px1 + px2) * 0.5, py1 + (py2 - py1) * 0.42)
                top_holder["isBallHolder"] = True
                return {
                    "ball": {"x": top_holder["x"], "y": top_holder["y"], "z": 1.05, "uv": est_uv, "conf": top_holder["holderConf"], "occluded": True, "mode": "HOLDER-SEED"},
                    "diag": diag,
                }
            return {"ball": None, "diag": diag}

        wx, wy = chosen["x"], chosen["y"]
        z_est = max(0.22, min(2.40, chosen["z"])) if chosen["holder"] else max(0.16, min(5.2, chosen["z"]))
        if self.omni_ball_smooth is not None and math.hypot(wx - self.omni_ball_smooth["x"], wy - self.omni_ball_smooth["y"]) < 4.5:
            wx = self.omni_ball_smooth["x"] * 0.30 + wx * 0.70
            wy = self.omni_ball_smooth["y"] * 0.30 + wy * 0.70
            z_est = self.omni_ball_smooth["z"] * 0.30 + z_est * 0.70
        self.omni_ball_smooth = {"x": wx, "y": wy, "z": z_est}

        snapped_holder = chosen["holder"]
        if snapped_holder is not None:
            snapped_holder["isBallHolder"] = True
        dt_v = max(0.02, min(0.25, (now_ms - prev["lastUpdateMs"]) / 1000.0)) if prev else 0.033
        same_lift_mode = bool(prev is not None and (prev["possessed"] == (snapped_holder is not None)))
        raw_vx = max(-14.0, min(14.0, (wx - prev["x"]) / dt_v)) if same_lift_mode else 0.0
        raw_vy = max(-14.0, min(14.0, (wy - prev["y"]) / dt_v)) if same_lift_mode else 0.0
        raw_vz = max(-8.0, min(8.0, (z_est - prev["z"]) / dt_v)) if same_lift_mode else 0.0
        vx = raw_vx * 0.45 + prev.get("vx", 0.0) * 0.55 if same_lift_mode else 0.0
        vy = raw_vy * 0.45 + prev.get("vy", 0.0) * 0.55 if same_lift_mode else 0.0
        vz = raw_vz * 0.45 + prev.get("vz", 0.0) * 0.55 if same_lift_mode else 0.0
        self.omni_ball_track = {
            "x": wx, "y": wy, "z": z_est, "u": chosen["u"], "v": chosen["v"],
            "vx": vx, "vy": vy, "vz": vz,
            "possessed": snapped_holder is not None,
            "occluded": bool(chosen["occluded"]),
            "holderX": snapped_holder["x"] if snapped_holder else (prev["holderX"] if prev else wx),
            "holderY": snapped_holder["y"] if snapped_holder else (prev["holderY"] if prev else wy),
            "holderVx": max(-0.8, min(0.8, (snapped_holder["x"] - prev["holderX"]) * 0.45 + prev.get("holderVx", 0.0) * 0.55)) if (snapped_holder and prev) else 0.0,
            "holderVy": max(-0.8, min(0.8, (snapped_holder["y"] - prev["holderY"]) * 0.45 + prev.get("holderVy", 0.0) * 0.55)) if (snapped_holder and prev) else 0.0,
            "holderMiss": 0,
            "lastSeenMs": (prev["lastSeenMs"] if prev else now_ms) if chosen["occluded"] else now_ms,
            "lastUpdateMs": now_ms,
            "missed": 0,
        }
        mode = f"LOCK [{chosen['src'].upper()}"
        if chosen["hasConsensus"]:
            mode += "+CONS"
        if chosen["highArc"]:
            mode += "+ARC"
        if snapped_holder is not None:
            mode += "+HLD"
        elif chosen["nearRim"]:
            mode += "+RIM"
        mode += "]"
        return {
            "ball": {
                "x": wx, "y": wy, "z": z_est,
                "uv": (chosen["u"], chosen["v"]),
                "conf": chosen["conf"],
                "occluded": chosen["occluded"],
                "mode": mode,
                "src": chosen["src"],
            },
            "diag": diag,
        }


def draw_court_wireframe(img: np.ndarray, H: np.ndarray | None):
    if H is None:
        return
    hl, hw = NBA_SPEC["length"] / 2.0, NBA_SPEC["width"] / 2.0
    # Draw perimeter, half-court, and two paint boxes
    segments = [
        [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)],
        [(0, -hw), (0, hw)],
        [(-hl, -2.4384), (-hl + 5.7912, -2.4384), (-hl + 5.7912, 2.4384), (-hl, 2.4384)],
        [(hl, -2.4384), (hl - 5.7912, -2.4384), (hl - 5.7912, 2.4384), (hl, 2.4384)],
    ]
    overlay = img.copy()
    for poly in segments:
        pts = []
        for x, y in poly:
            v = H @ np.array([x, y, 1.0], dtype=np.float64)
            if abs(v[2]) > 1e-6:
                pts.append((int(round(v[0] / v[2])), int(round(v[1] / v[2]))))
        for i in range(len(pts) - 1):
            cv2.line(overlay, pts[i], pts[i + 1], (255, 220, 90), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)


def render_row(
    bgr: np.ndarray,
    frame_idx: int,
    cal,
    players: list[dict],
    rim_boxes: list[dict],
    res: dict,
    clip_name: str,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    vis = bgr.copy()
    draw_court_wireframe(vis, cal.H_floor_to_image if (cal and cal.ok) else None)

    # Draw court-gated players
    for pl in players:
        x1, y1, x2, y2 = [int(round(v)) for v in pl["local"]]
        if pl["role"] == "referee":
            col, thick = (180, 180, 180), 1
        elif pl["isBallHolder"]:
            col, thick = (0, 230, 255), 3  # bright gold/yellow
        else:
            col, thick = (240, 170, 60), 2  # soft cyan-blue
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
        if pl["holderConf"] >= 0.15 or pl["isBallHolder"]:
            lbl = f"H:{pl['holderConf']:.2f}" + ("*" if pl["isBallHolder"] else "")
            cv2.putText(vis, lbl, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)

    # Draw detected/kp57 rim centers
    for rb in rim_boxes:
        cx, cy = int(round(rb["cx"])), int(round(rb["cy"]))
        cv2.drawMarker(vis, (cx, cy), (0, 140, 255), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)

    diag = res["diag"]
    ball = res["ball"]
    ru, rv = diag["raw_tmp_uv"]

    # Draw Top-5 MHT peaks (small cyan dots)
    for ki, (pu, pv, pp) in enumerate(diag["topk_uvp"]):
        if ki == 0:
            continue
        cv2.circle(vis, (int(round(pu)), int(round(pv))), 5, (255, 255, 100), 1, cv2.LINE_AA)

    # Did gating override or reject raw TMP?
    raw_overridden = False
    if diag["p_clear_blur"] >= 0.38:
        if ball is None or ball["uv"] is None:
            raw_overridden = True
        else:
            bu, bv = ball["uv"]
            if math.hypot(bu - ru, bv - rv) > 25.0:
                raw_overridden = True

    if raw_overridden:
        rx, ry = int(round(ru)), int(round(rv))
        cv2.drawMarker(vis, (rx, ry), (60, 60, 255), cv2.MARKER_TILTED_CROSS, 22, 3, cv2.LINE_AA)
        rej_tag = ",".join(diag["reject_reasons"][:2]) if diag["reject_reasons"] else "OVERRIDDEN"
        cv2.putText(vis, f"RAW-TMP {rej_tag}", (max(10, rx - 75), max(22, ry - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 255), 2, cv2.LINE_AA)

    # Draw FINAL gated ball
    if ball is not None and ball["uv"] is not None:
        bu, bv = ball["uv"]
        bx, by = int(round(bu)), int(round(bv))
        is_carry = ball["occluded"]
        b_col = (0, 200, 255) if is_carry else (40, 255, 60)  # Amber for CARRY, bright green for LOCK
        cv2.circle(vis, (bx, by), 18, b_col, 3, cv2.LINE_AA)
        cv2.circle(vis, (bx, by), 3, b_col, -1, cv2.LINE_AA)
        if raw_overridden:
            cv2.line(vis, (int(round(ru)), int(round(rv))), (bx, by), (0, 230, 255), 1, cv2.LINE_AA)

    # Resize full frame panel to 768x432
    left = cv2.resize(vis, (768, 432), interpolation=cv2.INTER_AREA)

    # Build 432x432 3x zoom crop on FINAL gated ball (or raw TMP if cleanly abstained)
    zoom_sz = 432
    half_crop = 72  # 144x144 source -> 432x432 = 3.0x zoom!
    if ball is not None and ball["uv"] is not None:
        zcx, zcy = ball["uv"]
        zoom_title = f"3x ZOOM: FINAL {ball['mode']}"
        ring_col = (0, 200, 255) if ball["occluded"] else (40, 255, 60)
    else:
        zcx, zcy = ru, rv
        zoom_title = "3x ZOOM: ABSTAINED (RAW TMP REJECTED)"
        ring_col = (60, 60, 255)

    cx_i = int(round(max(half_crop, min(w - half_crop, zcx))))
    cy_i = int(round(max(half_crop, min(h - half_crop, zcy))))
    crop = bgr[cy_i - half_crop : cy_i + half_crop, cx_i - half_crop : cx_i + half_crop].copy()
    right = cv2.resize(crop, (zoom_sz, zoom_sz), interpolation=cv2.INTER_CUBIC)
    # Draw crisp non-occluding hairline reticle at exact ball point inside zoom
    rel_x = int(round((zcx - (cx_i - half_crop)) * (zoom_sz / (2.0 * half_crop))))
    rel_y = int(round((zcy - (cy_i - half_crop)) * (zoom_sz / (2.0 * half_crop))))
    if ball is not None and ball["uv"] is not None:
        cv2.circle(right, (rel_x, rel_y), 26, ring_col, 2, cv2.LINE_AA)
        cv2.line(right, (rel_x - 38, rel_y), (rel_x - 28, rel_y), ring_col, 2, cv2.LINE_AA)
        cv2.line(right, (rel_x + 28, rel_y), (rel_x + 38, rel_y), ring_col, 2, cv2.LINE_AA)
        cv2.line(right, (rel_x, rel_y - 38), (rel_x, rel_y - 28), ring_col, 2, cv2.LINE_AA)
        cv2.line(right, (rel_x, rel_y + 28), (rel_x, rel_y + 38), ring_col, 2, cv2.LINE_AA)
    else:
        cv2.drawMarker(right, (rel_x, rel_y), (60, 60, 255), cv2.MARKER_TILTED_CROSS, 30, 3, cv2.LINE_AA)

    # Top status banners
    cv2.rectangle(left, (0, 0), (768, 34), (18, 20, 26), -1)
    if ball is not None:
        st_txt = (
            f"{clip_name} f={frame_idx} | {ball['mode']} conf={ball['conf']:.2f} "
            f"| 3D=({ball['x']:+.1f},{ball['y']:+.1f},z={ball['z']:.1f}m) | pTMP={diag['p_clear_blur']:.2f}"
        )
        st_col = (0, 215, 255) if ball["occluded"] else (80, 255, 110)
    else:
        rej = ",".join(diag["reject_reasons"]) if diag["reject_reasons"] else "LOW-CONF"
        st_txt = f"{clip_name} f={frame_idx} | CLEAN ABSTAIN ({rej}) | pTMP={diag['p_clear_blur']:.2f}"
        st_col = (120, 140, 255)
    cv2.putText(left, st_txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, st_col, 1, cv2.LINE_AA)

    cv2.rectangle(right, (0, 0), (zoom_sz, 34), (18, 20, 26), -1)
    cv2.putText(right, zoom_title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ring_col, 1, cv2.LINE_AA)

    sep = np.full((432, 4, 3), 45, dtype=np.uint8)
    return np.concatenate([left, sep, right], axis=1)


def run_clip_audit(
    sess: ort.InferenceSession,
    video_path: Path,
    out_jpg: Path,
    clip_name: str,
    warmup_start: int,
    target_frames: list[int],
    fps_override: float | None = None,
):
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Cannot open {video_path}"
    fps = fps_override or float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    dt_ms = 1000.0 / max(1.0, fps)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_f = max(target_frames)

    cap.set(cv2.CAP_PROP_POS_FRAMES, warmup_start)
    prev_feat_1 = np.zeros((1, 32, 96, 160), dtype=np.float32)
    prev_feat_2 = np.zeros((1, 32, 96, 160), dtype=np.float32)
    prev_mem = np.zeros((1, 32, 48, 80), dtype=np.float32)
    prev_pix_1 = None
    prev_pix_2 = None

    tracker = GatedBallTracker()
    last_cal = None
    target_set = set(target_frames)
    rows = []
    step_idx = 0
    now_ms = 0.0

    print(f"\n=== {clip_name} ({video_path.name}, {w}x{h} @ {fps:.1f}fps) warmup={warmup_start}..{max_f} ===")
    t0 = time.time()
    for fidx in range(warmup_start, max_f + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        pix = preprocess_frame(bgr, 640, 384)
        if prev_pix_1 is None:
            prev_pix_1 = pix.copy()
            prev_pix_2 = pix.copy()

        feeds = {
            "pixel_values": pix,
            "prev_feat_1": prev_feat_1,
            "prev_feat_2": prev_feat_2,
            "prev_mem": prev_mem,
            "prev_pixel_1": prev_pix_1,
            "prev_pixel_2": prev_pix_2,
        }
        outs = sess.run(None, feeds)
        out_map = {o.name: v for o, v in zip(sess.get_outputs(), outs)}

        curr_feat = out_map["curr_feat"].astype(np.float32)
        curr_mem = out_map["curr_mem"].astype(np.float32)
        if step_idx == 0:
            prev_feat_1 = curr_feat.copy()
            prev_feat_2 = curr_feat.copy()
            prev_mem = curr_mem.copy()
            prev_pix_1 = pix.copy()
            prev_pix_2 = pix.copy()
        else:
            prev_feat_2 = prev_feat_1
            prev_feat_1 = curr_feat
            prev_pix_2 = prev_pix_1
            prev_pix_1 = pix
            if step_idx % 10 == 0:
                prev_mem = curr_mem

        # Solve 3D camera
        coords = out_map["court_coords"][0]  # [57, 2]
        scores = out_map["court_scores"][0]  # [57]
        kp57_px = np.column_stack([coords[:, 0] * w, coords[:, 1] * h])
        cal = solve_camera_3d(kp57_px, scores, (w, h), league="nba", min_conf=0.35, estimate_distortion=False)
        if cal.ok and cal.H_floor_to_image is not None:
            last_cal = cal
        use_cal = cal if (cal.ok and cal.H_floor_to_image is not None) else last_cal
        Hinv = np.linalg.inv(use_cal.H_floor_to_image) if (use_cal and use_cal.H_floor_to_image is not None) else None

        color_rgb = cv2.cvtColor(cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        players, rim_boxes, det_ball_cands = tracker.parse_players_and_rims(
            out_map["det_boxes"][0],
            out_map["det_scores"][0],
            out_map["det_holder_scores"][0],
            kp57_px,
            scores,
            use_cal,
            Hinv,
            color_rgb,
            w,
            h,
            kappa=0.0,
        )
        ball_topk_arr = out_map.get("ball_topk", None)
        if ball_topk_arr is None and "ball_hm_grid" in out_map:
            grid = out_map["ball_hm_grid"][0, 0]  # [48, 80]
            gh, gw = grid.shape
            dil = cv2.dilate(grid, np.ones((3, 3), np.uint8))
            ys, xs = np.where((grid >= dil) & (grid >= 0.10))
            peaks = sorted([(float(grid[y, x]), (x + 0.5) / gw, (y + 0.5) / gh) for y, x in zip(ys, xs)], reverse=True)[:5]
            ball_topk_arr = np.zeros((1, 5, 3), dtype=np.float32)
            for pi, (pp, px, py) in enumerate(peaks):
                ball_topk_arr[0, pi] = (px, py, pp)
        res = tracker.lift_ball_3d(
            out_map["ball_xy"][0],
            out_map["ball_vis_probs"][0],
            det_ball_cands,
            players,
            rim_boxes,
            use_cal,
            Hinv,
            w,
            h,
            0.0,
            color_rgb,
            ball_topk_arr,
            now_ms,
        )

        if fidx in target_set:
            ball = res["ball"]
            diag = res["diag"]
            ru, rv = diag["raw_tmp_uv"]
            if ball is not None and ball["uv"] is not None:
                bu, bv = ball["uv"]
                delta = math.hypot(bu - ru, bv - rv)
                print(
                    f"  f={fidx:3d}: {ball['mode']:22s} uv=({bu:6.1f},{bv:5.1f}) "
                    f"3D=({ball['x']:+5.1f},{ball['y']:+5.1f},z={ball['z']:.1f}) "
                    f"rawTMP=({ru:6.1f},{rv:5.1f}) p={diag['p_clear_blur']:.2f} dRaw={delta:5.1f}px rej={diag['reject_reasons']}"
                )
            else:
                print(
                    f"  f={fidx:3d}: ABSTAIN                rawTMP=({ru:6.1f},{rv:5.1f}) "
                    f"p={diag['p_clear_blur']:.2f} rej={diag['reject_reasons']}"
                )
            rows.append(render_row(bgr, fidx, use_cal, players, rim_boxes, res, clip_name))

        step_idx += 1
        now_ms += dt_ms

    cap.release()
    elapsed = time.time() - t0
    print(f"  Done {step_idx} frames in {elapsed:.1f}s ({step_idx / max(1e-3, elapsed):.1f} fps CPU)")

    # Stack rows with thin dark dividers + legend footer
    spacer = np.full((4, rows[0].shape[1], 3), 30, dtype=np.uint8)
    stacked = []
    for i, r in enumerate(rows):
        if i > 0:
            stacked.append(spacer)
        stacked.append(r)
    footer = np.full((34, rows[0].shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(
        footer,
        "Sim2Rim-Omni v8 + Live Gating/MHT | GREEN=Locked Ball  AMBER=Occluded Carry/Flight  RED X=Rejected Raw TMP  GOLD BOX=Ball-Holder  DIAMOND=Rim  CYAN DOTS=Top-5 Peaks",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (215, 220, 230),
        1,
        cv2.LINE_AA,
    )
    stacked.append(footer)
    sheet = np.concatenate(stacked, axis=0)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"  Saved -> {out_jpg} ({sheet.shape[1]}x{sheet.shape[0]})")


def main():
    model_path = Path("out/court_kp_edge/web_models/omni_v8_640_full_fp16.onnx")
    out_dir = Path("out/omni_v8/gated_viz")
    out_dir.mkdir(parents=True, exist_ok=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])

    run_clip_audit(
        sess,
        Path("out/court_kp_edge/viz3d_bundles/suns_mavs_yt_30fps/source.mp4"),
        out_dir / "v8_gated_suns_live.jpg",
        "SUNS-MAVS (LIVE)",
        warmup_start=90,
        target_frames=[120, 145, 170, 195, 220],
    )
    run_clip_audit(
        sess,
        Path("out/court_kp_edge/viz3d_bundles/suns_mavs_yt_30fps/source.mp4"),
        out_dir / "v8_gated_suns_hard.jpg",
        "SUNS-MAVS (HARD WING)",
        warmup_start=225,
        target_frames=[252, 258, 264, 270, 276],
    )
    run_clip_audit(
        sess,
        Path("out/court_kp_edge/viz3d_bundles/celtics_knicks_g1_30fps/source.mp4"),
        out_dir / "v8_gated_celtics.jpg",
        "CELTICS-KNICKS",
        warmup_start=30,
        target_frames=[60, 95, 130, 165, 200],
    )
    run_clip_audit(
        sess,
        Path("out/court_kp_edge/viz3d_bundles/nuggets_clippers_g1/source.mp4"),
        out_dir / "v8_gated_nuggets.jpg",
        "NUGGETS-CLIPPERS",
        warmup_start=0,
        target_frames=[10, 15, 20, 25, 30],
    )


if __name__ == "__main__":
    main()
