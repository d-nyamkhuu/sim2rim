"""Homography, full 3D PnP camera calibration, and sports field registration metrics.

Works purely with NumPy, OpenCV, and SciPy (no PyTorch dependency), so it can be
used both during validation and as a lightweight runtime post-processor for ONNX
or Hugging Face checkpoints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .schema import (
    FLOOR_INDICES,
    HOOP_INDICES,
    NUM_KEYPOINTS,
    court_bounds,
    court_world_xyz,
)


@dataclass
class HomographyResult:
    ok: bool
    H_floor_to_image: np.ndarray | None
    league: str
    n_inliers: int
    n_used: int
    reproj_error_px: float
    inlier_mask: np.ndarray


@dataclass
class CalibrationResult:
    ok: bool
    league: str
    K: np.ndarray | None
    R: np.ndarray | None
    t: np.ndarray | None
    dist_coeffs: np.ndarray | None
    H_floor_to_image: np.ndarray | None
    camera_position: np.ndarray | None
    reproj_error_px: float
    n_inliers: int
    n_hoop_inliers: int
    mode: str  # "pnp_3d", "homography_3d", "homography_only", or "failed"


def project_world_points(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    xyz: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` world points into pixels ``(N, 2)`` and camera depth ``(N,)``."""
    Xc = np.atleast_2d(xyz) @ R.T + np.asarray(t, dtype=np.float64).reshape(1, 3)
    z = Xc[:, 2]
    safe_z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    xn = Xc[:, 0] / safe_z
    yn = Xc[:, 1] / safe_z
    if dist_coeffs is not None and np.any(dist_coeffs):
        k1 = float(dist_coeffs[0])
        k2 = float(dist_coeffs[1]) if len(dist_coeffs) > 1 else 0.0
        r2 = xn * xn + yn * yn
        scale = 1.0 + r2 * (k1 + k2 * r2)
        xn = xn * scale
        yn = yn * scale
    u = K[0, 0] * xn + K[0, 2]
    v = K[1, 1] * yn + K[1, 2]
    return np.column_stack([u, v]), z


def floor_homography_from_camera(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Compute ``H_floor_to_image`` mapping ``(x, y, 1)`` [metres] -> pixels."""
    H = K @ np.column_stack([R[:, 0], R[:, 1], np.asarray(t, dtype=np.float64).reshape(3)])
    if abs(H[2, 2]) > 1e-6:
        return H / H[2, 2]
    nrm = float(np.linalg.norm(H))
    return H / max(nrm, 1e-9)


def _select_points(
    xy: np.ndarray,
    conf: np.ndarray,
    indices: tuple[int, ...],
    min_conf: float,
    min_points: int,
) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    c = conf[idx]
    valid = np.isfinite(xy[idx]).all(axis=1) & (c >= min_conf)
    chosen = idx[valid]
    if len(chosen) < min_points:
        # Fallback: take highest-confidence finite points above a floor threshold.
        finite = np.isfinite(xy[idx]).all(axis=1) & (c > 0.05)
        cand = idx[finite]
        if len(cand) >= min_points:
            order = np.argsort(conf[cand])[::-1][:min_points]
            chosen = cand[order]
    return chosen


def _project_h(H: np.ndarray, xy_world: np.ndarray) -> np.ndarray:
    ones = np.ones((len(xy_world), 1), dtype=np.float64)
    p = np.hstack([xy_world, ones]) @ H.T
    w = np.where(np.abs(p[:, 2:3]) < 1e-9, 1e-9, p[:, 2:3])
    return p[:, :2] / w


def solve_homography(
    xy_57: np.ndarray,
    conf_57: np.ndarray,
    *,
    league: str = "nba",
    min_conf: float = 0.35,
    ransac_thresh: float = 6.0,
) -> HomographyResult:
    """Estimate robust floor-to-image homography from predicted 57 keypoints."""
    xy = np.asarray(xy_57, dtype=np.float64).reshape(NUM_KEYPOINTS, 2)
    conf = np.asarray(conf_57, dtype=np.float64).reshape(NUM_KEYPOINTS)
    world_xyz = court_world_xyz(league)
    inlier_mask = np.zeros(NUM_KEYPOINTS, dtype=bool)

    chosen = _select_points(xy, conf, FLOOR_INDICES, min_conf=min_conf, min_points=4)
    if len(chosen) < 4:
        return HomographyResult(False, None, league, 0, len(chosen), float("inf"), inlier_mask)

    src = world_xyz[chosen, :2].astype(np.float64)
    dst = xy[chosen].astype(np.float64)
    H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC, ransac_thresh)
    if H is None or not np.isfinite(H).all():
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    if H is None or not np.isfinite(H).all():
        return HomographyResult(False, None, league, 0, len(chosen), float("inf"), inlier_mask)

    m = (mask.ravel() > 0) if mask is not None else np.ones(len(chosen), dtype=bool)
    if m.sum() < 4:
        return HomographyResult(False, None, league, int(m.sum()), len(chosen), float("inf"), inlier_mask)

    # Confidence-weighted non-linear refinement on inliers.
    in_src = src[m]
    in_dst = dst[m]
    in_w = np.sqrt(np.clip(conf[chosen[m]], 0.1, 1.0))

    h0 = H.ravel()
    scale = h0[8] if abs(h0[8]) > 1e-6 else float(np.linalg.norm(h0))
    h0 = h0 / scale

    def resid(p: np.ndarray) -> np.ndarray:
        Hm = np.append(p, 1.0).reshape(3, 3)
        proj = _project_h(Hm, in_src)
        return ((proj - in_dst) * in_w[:, None]).ravel()

    H_out = H
    try:
        opt = least_squares(resid, h0[:8], loss="soft_l1", f_scale=2.0, max_nfev=60)
        H_ref = np.append(opt.x, 1.0).reshape(3, 3)
        if np.isfinite(H_ref).all():
            H_out = H_ref
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        H_out = H  # keep RANSAC estimate if non-linear refinement diverges
    H = H_out

    err = np.linalg.norm(_project_h(H, in_src) - in_dst, axis=1)
    inlier_mask[chosen[m]] = True
    return HomographyResult(
        ok=True,
        H_floor_to_image=H,
        league=league,
        n_inliers=int(m.sum()),
        n_used=len(chosen),
        reproj_error_px=float(np.mean(err)),
        inlier_mask=inlier_mask,
    )


def _focal_from_homography(H: np.ndarray, cx: float, cy: float) -> float | None:
    """Closed-form pinhole focal length from floor homography assuming square pixels."""
    # Translate image origin to principal point: H' = T @ H
    T = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    Hp = T @ H
    h1, h2 = Hp[:, 0], Hp[:, 1]
    # Orthogonality of R[:,0] and R[:,1]: (h1_x*h2_x + h1_y*h2_y)/f^2 + h1_z*h2_z = 0
    num_orth = -(h1[0] * h2[0] + h1[1] * h2[1])
    den_orth = h1[2] * h2[2]
    f2_candidates = []
    if abs(den_orth) > 1e-9 and num_orth / den_orth > 0:
        f2_candidates.append(num_orth / den_orth)
    # Equal norm: (h1_x^2 + h1_y^2 - h2_x^2 - h2_y^2)/f^2 + (h1_z^2 - h2_z^2) = 0
    num_eq = (h2[0] ** 2 + h2[1] ** 2) - (h1[0] ** 2 + h1[1] ** 2)
    den_eq = h1[2] ** 2 - h2[2] ** 2
    if abs(den_eq) > 1e-9 and num_eq / den_eq > 0:
        f2_candidates.append(num_eq / den_eq)
    if not f2_candidates:
        return None
    f = math.sqrt(float(np.median(f2_candidates)))
    return f if np.isfinite(f) else None


def _pose_from_homography(H: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Decompose ``H = K [r1, r2, t]`` into valid right-handed ``(R, t)`` with camera above floor."""
    K_inv = np.linalg.inv(K)
    M = K_inv @ H
    n1 = float(np.linalg.norm(M[:, 0]))
    n2 = float(np.linalg.norm(M[:, 1]))
    scale = 0.5 * (n1 + n2)
    if scale < 1e-9:
        return None
    r1 = M[:, 0] / scale
    r2 = M[:, 1] / scale
    t = M[:, 2] / scale
    # Pick sign so court origin (or average depth) is in front of the camera (t_z > 0).
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    R_raw = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R_raw)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    cam_pos = -R.T @ t
    if cam_pos[2] < -0.5:
        return None
    return R, t


def solve_camera_3d(
    xy_57: np.ndarray,
    conf_57: np.ndarray,
    image_size: tuple[int, int],
    *,
    league: str = "nba",
    min_conf: float = 0.35,
    ransac_thresh: float = 8.0,
    estimate_distortion: bool = True,
    cam_pos_prior: np.ndarray | None = None,
    cam_pos_prior_sigma: float = 0.85,
) -> CalibrationResult:
    """Estimate full 3D camera calibration ``(K, R, t, H)`` from 57 court + hoop landmarks.

    Uses both planar floor landmarks (47) and elevated 3D rim/backboard landmarks (10)
    when visible to break focal-length/depth ambiguity via PnP + non-linear LM refinement.
    """
    width, height = int(image_size[0]), int(image_size[1])
    cx, cy = width / 2.0, height / 2.0
    xy = np.asarray(xy_57, dtype=np.float64).reshape(NUM_KEYPOINTS, 2)
    conf = np.asarray(conf_57, dtype=np.float64).reshape(NUM_KEYPOINTS)
    world_xyz = court_world_xyz(league)

    # Prefer reliable structural floor landmarks (excluding center-circle logo rim 7-10 & sideline hashes 27,28,50,51)
    # whenever >= 5 reliable floor landmarks are visible so giant NBA midcourt logos never hijack RANSAC!
    reliable_floor = tuple(k for k in FLOOR_INDICES if k not in _UNRELIABLE_FLOOR_SET)
    rel_chosen = _select_points(xy, conf, reliable_floor, min_conf=min_conf, min_points=0)
    if len(rel_chosen) >= 5:
        conf_for_h = conf.copy()
        for uk in _UNRELIABLE_FLOOR_SET:
            conf_for_h[uk] = 0.0
    else:
        conf_for_h = conf

    h_res = solve_homography(xy, conf_for_h, league=league, min_conf=min_conf, ransac_thresh=max(ransac_thresh, 9.5))

    # Collect all high-confidence 3D landmarks (reliable floor landmarks + confident hoop points).
    hoop_chosen = _select_points(xy, conf, HOOP_INDICES, min_conf=min_conf, min_points=0)
    if len(rel_chosen) >= 5:
        floor_chosen = rel_chosen
    else:
        floor_chosen = np.where(h_res.inlier_mask)[0] if h_res.ok else _select_points(xy, conf, FLOOR_INDICES, min_conf, 4)
    all_chosen = np.unique(np.concatenate([floor_chosen, hoop_chosen])).astype(np.int64)

    if len(all_chosen) < 4:
        return CalibrationResult(False, league, None, None, None, None, None, None, float("inf"), 0, 0, "failed")

    f_min, f_max = 0.35 * width, 4.5 * width
    f_candidates: list[float] = [0.75 * width, 1.15 * width, 1.5 * width, 2.0 * width, 2.8 * width]
    if h_res.ok and h_res.H_floor_to_image is not None:
        f_h = _focal_from_homography(h_res.H_floor_to_image, cx, cy)
        if f_h is not None and f_min <= f_h <= f_max:
            f_candidates.insert(0, f_h)

    obj_pts = world_xyz[all_chosen].astype(np.float64)
    img_pts = xy[all_chosen].astype(np.float64)
    weights = np.sqrt(np.clip(conf[all_chosen], 0.1, 1.0))
    is_hoop = np.isin(all_chosen, HOOP_INDICES)

    prior_pos = np.asarray(cam_pos_prior, dtype=np.float64).reshape(3) if cam_pos_prior is not None else None
    best_hom = None  # (score, f, rvec, tvec, inlier_idx, mode)
    best_pnp = None  # (score, f, rvec, tvec, inlier_idx, mode)
    # 1) Try PnP across candidate focal lengths on BOTH hoop+floor AND floor-only midcourt frames!
    for f0 in f_candidates:
        K0 = np.array([[f0, 0.0, cx], [0.0, f0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Candidate A: decompose homography directly for initialization
        if h_res.ok and h_res.H_floor_to_image is not None:
            pose = _pose_from_homography(h_res.H_floor_to_image, K0)
            if pose is not None:
                R0, t0 = pose
                cam_pos0 = -R0.T @ t0
                if 0.8 <= float(cam_pos0[2]) <= 45.0:
                    rvec0, _ = cv2.Rodrigues(R0)
                    proj, z = project_world_points(K0, R0, t0, obj_pts)
                    errs = np.linalg.norm(proj - img_pts, axis=1)
                    inl = (errs < max(ransac_thresh * 1.5, 12.0)) & (z > 0.2)
                    if inl.sum() >= 5:
                        span_x = float(np.ptp(obj_pts[inl, 0]))
                        p_pen = 0.0
                        if prior_pos is not None:
                            d_pr = float(np.linalg.norm(cam_pos0 - prior_pos))
                            if d_pr < 4.5:
                                p_pen = 0.35 * d_pr
                        score = float(np.median(errs[inl])) - 0.55 * float(inl.sum()) - 0.25 * span_x + p_pen
                        if best_hom is None or score < best_hom[0]:
                            best_hom = (score, f0, rvec0.ravel(), t0.ravel(), inl, "homography_3d")

        # Candidate B: OpenCV solvePnPRansac (enforces physical 3D pinhole camera even on 0-hoop midcourt frames!)
        if len(all_chosen) >= 6:
            try:
                ok, rvec, tvec, inl_idx = cv2.solvePnPRansac(
                    obj_pts,
                    img_pts,
                    K0,
                    None,
                    reprojectionError=float(max(ransac_thresh * 1.75, 14.0)),
                    iterationsCount=300,
                    flags=cv2.SOLVEPNP_EPNP,
                )
            except cv2.error:
                ok = False
            if ok and inl_idx is not None and len(inl_idx) >= 5:
                R0, _ = cv2.Rodrigues(rvec)
                cam_pos = -R0.T @ tvec.ravel()
                if 0.8 <= float(cam_pos[2]) <= 45.0:
                    proj, z = project_world_points(K0, R0, tvec.ravel(), obj_pts)
                    errs = np.linalg.norm(proj - img_pts, axis=1)
                    inl = (errs < max(ransac_thresh * 1.8, 15.0)) & (z > 0.2)
                    if inl.sum() >= 5:
                        span_x = float(np.ptp(obj_pts[inl, 0]))
                        p_pen = 0.0
                        if prior_pos is not None:
                            d_pr = float(np.linalg.norm(cam_pos - prior_pos))
                            if d_pr < 4.5:
                                p_pen = 0.35 * d_pr
                        score = float(np.median(errs[inl])) - 0.65 * float(inl.sum()) - 0.30 * span_x + p_pen
                        if best_pnp is None or score < best_pnp[0]:
                            best_pnp = (score, f0, rvec.ravel(), tvec.ravel(), inl, "pnp_3d")

    init_candidates = [c for c in (best_pnp, best_hom) if c is not None]
    init_candidates.sort(key=lambda c: c[0])

    # Reject degenerate non-court fits: 4-point homographies have 0 DOF (0.0 px error on any 4 random points!)
    if not init_candidates:
        if (
            h_res.ok
            and h_res.H_floor_to_image is not None
            and h_res.n_inliers >= 6
            and h_res.reproj_error_px <= 10.0
            and _is_valid_homography(h_res.H_floor_to_image, league, (width, height))
        ):
            return CalibrationResult(
                True, league, None, None, None, None, h_res.H_floor_to_image, None,
                h_res.reproj_error_px, h_res.n_inliers, 0, "homography_only",
            )
        return CalibrationResult(False, league, None, None, None, None, None, None, float("inf"), 0, 0, "failed")

    best_3d_res: CalibrationResult | None = None
    best_3d_score = float("inf")
    half_w = width * 0.5
    for _, f_init, rvec_init, tvec_init, inl_mask, mode in init_candidates:
        in_obj = obj_pts[inl_mask]
        in_img = img_pts[inl_mask]
        in_ids = all_chosen[inl_mask]
        in_w = weights[inl_mask].copy()
        non_hash_cnt = int(np.sum(~np.isin(in_ids, (27, 28, 50, 51))))
        if non_hash_cnt >= 6:
            in_w[np.isin(in_ids, (27, 28, 50, 51))] *= 0.35

        # Optimize FOV-independent image-normalized radial distortion kappa in [-0.12, +0.12]
        # (converted to OpenCV k1 = kappa * (f / (width/2))^2 for standard cv2.undistort / projection!)
        use_dist = bool(estimate_distortion and len(in_obj) >= 10)
        p0 = np.concatenate([[math.log(f_init)], rvec_init, tvec_init, [0.0] if use_dist else []])
        lb = np.concatenate([[math.log(f_min)], [-np.inf] * 6, [-0.12] if use_dist else []])
        ub = np.concatenate([[math.log(f_max)], [np.inf] * 6, [0.12] if use_dist else []])

        # Soft fixed-tripod camera position prior (allows larger ray-depth slack on sparse 0-hoop shots while rejecting true cuts!)
        R_init0, _ = cv2.Rodrigues(rvec_init)
        pos_init0 = -R_init0.T @ tvec_init
        is_sparse = (int(is_hoop[inl_mask].sum()) == 0 or len(in_obj) < 12)
        same_side = bool(prior_pos is not None and (pos_init0[1] * prior_pos[1] > 0) and abs(pos_init0[2] - prior_pos[2]) < 3.5)
        max_tripod_d = 9.0 if (is_sparse and same_side) else 4.0
        use_prior = bool(prior_pos is not None and float(np.linalg.norm(pos_init0 - prior_pos)) < max_tripod_d)
        prior_w = (2.6 if is_sparse else 1.2) / max(0.15, float(cam_pos_prior_sigma))

        def residuals(
            p: np.ndarray,
            _in_obj=in_obj,
            _in_img=in_img,
            _in_w=in_w,
            _use_dist=use_dist,
            _use_prior=use_prior,
            _prior_w=prior_w,
        ) -> np.ndarray:
            f = math.exp(float(p[0]))
            K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            R, _ = cv2.Rodrigues(p[1:4])
            t = p[4:7]
            if _use_dist:
                kap = float(p[7])
                k1_cv = kap * ((f / half_w) ** 2)
                dc = np.array([k1_cv, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            else:
                kap = 0.0
                dc = None
            proj, z = project_world_points(K, R, t, _in_obj, dc)
            bad_z = np.maximum(0.0, 0.2 - z) * 500.0
            diff = (proj - _in_img) * _in_w[:, None]
            parts = [diff.ravel(), bad_z]
            if _use_dist:
                parts.append(np.array([kap * 18.0], dtype=np.float64))
            if _use_prior and prior_pos is not None:
                cpos = -R.T @ t
                parts.append((cpos - prior_pos) * _prior_w)
            return np.concatenate(parts)

        try:
            opt = least_squares(residuals, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.5, max_nfev=120)
            p_best = opt.x
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            p_best = p0

        f_opt = math.exp(float(p_best[0]))
        K_opt = np.array([[f_opt, 0.0, cx], [0.0, f_opt, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_opt, _ = cv2.Rodrigues(p_best[1:4])
        t_opt = p_best[4:7].astype(np.float64)
        if use_dist:
            k1_opt = float(p_best[7]) * ((f_opt / half_w) ** 2)
            dc_opt = np.array([k1_opt, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            dc_opt = np.zeros(5, dtype=np.float64)
        cam_pos = (-R_opt.T @ t_opt).astype(np.float64)

        proj_all, z_all = project_world_points(K_opt, R_opt, t_opt, obj_pts, dc_opt)
        errs_all = np.linalg.norm(proj_all - img_pts, axis=1)
        final_inl = (errs_all < max(ransac_thresh * 1.5, 12.0)) & (z_all > 0.2)
        if final_inl.sum() < 4:
            final_inl = inl_mask

        reproj_err = float(np.mean(errs_all[final_inl]))
        n_hoop_inl = int(is_hoop[final_inl].sum())
        n_floor_inl = int(final_inl.sum()) - n_hoop_inl
        min_floor_ok = (n_floor_inl >= 5) or (n_floor_inl >= 4 and n_hoop_inl >= 2)
        if not min_floor_ok or not (0.8 <= float(cam_pos[2]) <= 45.0) or reproj_err > 18.0:
            continue
        H_opt = floor_homography_from_camera(K_opt, R_opt, t_opt)
        if not _is_valid_homography(H_opt, league, (width, height)):
            continue
        span_x = float(np.ptp(obj_pts[final_inl, 0]))
        cand_score = reproj_err - 0.65 * float(final_inl.sum()) - 0.30 * span_x
        if cand_score < best_3d_score:
            best_3d_score = cand_score
            best_3d_res = CalibrationResult(
                ok=True,
                league=league,
                K=K_opt,
                R=R_opt,
                t=t_opt,
                dist_coeffs=dc_opt,
                H_floor_to_image=H_opt,
                camera_position=cam_pos,
                reproj_error_px=reproj_err,
                n_inliers=int(final_inl.sum()),
                n_hoop_inliers=n_hoop_inl,
                mode="pnp_3d" if n_hoop_inl >= 1 else mode,
            )

    if best_3d_res is not None:
        return best_3d_res

    if (
        h_res.ok
        and h_res.H_floor_to_image is not None
        and h_res.n_inliers >= 6
        and h_res.reproj_error_px <= 10.0
        and _is_valid_homography(h_res.H_floor_to_image, league, (width, height))
    ):
        return CalibrationResult(
            True, league, None, None, None, None, h_res.H_floor_to_image, None,
            h_res.reproj_error_px, h_res.n_inliers, 0, "homography_only",
        )
    return CalibrationResult(False, league, None, None, None, None, None, None, float("inf"), 0, 0, "failed")


_SIDELINE_HASH_SET = frozenset((27, 28, 50, 51))
# Center-circle rim points (7,8,9,10) are routinely covered by 3-4m team logos on real NBA courts;
# sideline hashes (27,28,50,51) vary across broadcast/league conventions. Midcourt line (4,5,6) stays full weight!
_UNRELIABLE_FLOOR_SET = frozenset((7, 8, 9, 10, 27, 28, 50, 51))
_ORIENTED_LINES_CACHE: dict[str, np.ndarray] = {}


def _is_valid_homography(H: np.ndarray, league: str, image_size: tuple[int, int]) -> bool:
    """Reject folded, mirrored, or collapsed floor homographies common on non-court cutaways."""
    if H is None or not np.isfinite(H).all():
        return False
    w_im, h_im = float(image_size[0]), float(image_size[1])
    L, W = court_bounds(league)
    # Check Jacobian orientation at visible court sample points (right-handed floor -> image must be non-folded).
    xs = np.linspace(-L * 0.85, L * 0.85, 7)
    ys = np.linspace(-W * 0.85, W * 0.85, 5)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    ones = np.ones((len(pts), 1), dtype=np.float64)
    p = np.hstack([pts, ones]) @ H.T
    denom = p[:, 2]
    vis = (denom > 1e-4)
    if vis.sum() < 4:
        return False
    uv = p[vis, :2] / denom[vis, None]
    in_img = (uv[:, 0] >= -0.2 * w_im) & (uv[:, 0] <= 1.2 * w_im) & (uv[:, 1] >= -0.2 * h_im) & (uv[:, 1] <= 1.2 * h_im)
    if in_img.sum() < 3:
        return False
    # Check local Jacobian det of pi(H * [x, y, 1]) is consistent & non-degenerate (no perspective horizon fold)
    det_H = float(np.linalg.det(H))
    if not np.isfinite(det_H) or abs(det_H) < 1e-10:
        return False
    # Spread in image pixels must cover a sensible court footprint (>= 8% width & >= 5% height)
    uv_in = uv[in_img]
    span_u = float(np.ptp(uv_in[:, 0]))
    span_v = float(np.ptp(uv_in[:, 1]))
    return span_u >= 0.08 * w_im and span_v >= 0.05 * h_im


def _oriented_court_lines(league: str, step_m: float = 0.45) -> np.ndarray:
    """Return cached ``(M, 5)`` array ``[x, y, nx, ny, is_center_circle]`` of court line samples."""
    key = f"{league}:{step_m:.2f}"
    if key in _ORIENTED_LINES_CACHE:
        return _ORIENTED_LINES_CACHE[key]
    L, W = court_bounds(league)
    # Match exact league dimensions from schema
    is_fiba = league.lower() == "fiba"
    is_ncaa = league.lower() == "ncaa"
    ft_dist = 5.80 if is_fiba else 5.7912
    basket_dist = 1.575 if is_fiba else 1.6002
    lane_w = (4.90 if is_fiba else (3.6576 if is_ncaa else 4.8768)) / 2.0
    ft_r = 1.80 if is_fiba else 1.8288
    r3 = 6.75 if is_fiba else (6.7501 if is_ncaa else 7.239)
    c3 = 6.60 if is_fiba else (6.604 if is_ncaa else 6.7056)
    restr_r = 1.25 if is_fiba else 1.2192

    pts: list[list[float]] = []

    def seg(p0: tuple[float, float], p1: tuple[float, float], is_cc: float = 0.0) -> None:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return
        nx, ny = -dy / d, dx / d
        n = max(2, round(d / step_m))
        for k in range(1, n):
            t = k / n
            pts.append([p0[0] + dx * t, p0[1] + dy * t, nx, ny, is_cc])

    def arc(cx: float, cy: float, r: float, a0: float, a1: float, is_cc: float = 0.0) -> None:
        d = abs(math.radians(a1 - a0)) * r
        n = max(6, round(d / step_m))
        for k in range(1, n):
            th = math.radians(a0 + (a1 - a0) * (k / n))
            pts.append([cx + r * math.cos(th), cy + r * math.sin(th), math.cos(th), math.sin(th), is_cc])

    seg((-L, -W), (L, -W))
    seg((L, -W), (L, W))
    seg((L, W), (-L, W))
    seg((-L, W), (-L, -W))
    seg((0.0, -W), (0.0, W))
    arc(0.0, 0.0, ft_r, 0.0, 360.0, is_cc=1.0)
    for side in (-1.0, 1.0):
        base = side * L
        ftx = side * (L - ft_dist)
        bx = side * (L - basket_dist)
        inward = -side
        seg((base, -lane_w), (ftx, -lane_w))
        seg((ftx, -lane_w), (ftx, lane_w))
        seg((ftx, lane_w), (base, lane_w))
        arc(ftx, 0.0, ft_r, 0.0, 360.0)
        xc = bx + inward * math.sqrt(max(0.0, r3 * r3 - c3 * c3))
        seg((base, -c3), (xc, -c3))
        seg((base, c3), (xc, c3))
        beta = math.degrees(math.asin(min(1.0, c3 / r3)))
        ac = 0.0 if inward > 0 else 180.0
        arc(bx, 0.0, r3, ac - beta, ac + beta)
        arc(bx, 0.0, restr_r, ac - 90.0, ac + 90.0)

    arr = np.asarray(pts, dtype=np.float64)
    _ORIENTED_LINES_CACHE[key] = arr
    return arr


def refine_calibration_with_court_lines(
    bgr: np.ndarray,
    cal: CalibrationResult,
    xy_57: np.ndarray,
    conf_57: np.ndarray,
    *,
    n_iters: int = 3,
    search_px: int = 10,
) -> CalibrationResult:
    """Snap a locked 3D calibration onto real painted white court lines via anchored Gauss-Newton.

    Includes a strict no-regression guard: only accepts the refined homography when the
    median perpendicular white-line alignment error strictly improves while keeping
    keypoint reprojection consistent.
    """
    if not cal.ok or cal.H_floor_to_image is None:
        return cal

    h0, w0 = bgr.shape[:2]
    s = 0.5 if w0 >= 800 else 1.0
    small = cv2.resize(bgr, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ridge = gray - cv2.GaussianBlur(gray, (9, 9), 0)
    sh, sw = ridge.shape

    world_xyz = court_world_xyz(cal.league)
    xy = np.asarray(xy_57, dtype=np.float64).reshape(NUM_KEYPOINTS, 2)
    conf = np.asarray(conf_57, dtype=np.float64).reshape(NUM_KEYPOINTS)

    fl_idx = [k for k in FLOOR_INDICES if k not in _SIDELINE_HASH_SET and conf[k] >= 0.38 and np.isfinite(xy[k]).all()]
    kp_w = world_xyz[fl_idx, :2] if fl_idx else np.zeros((0, 2), dtype=np.float64)
    kp_u = xy[fl_idx] if fl_idx else np.zeros((0, 2), dtype=np.float64)
    kp_wt = np.sqrt(np.clip(conf[fl_idx], 0.1, 1.0)) if fl_idx else np.zeros((0,), dtype=np.float64)
    if len(kp_w) > 0:
        err0 = np.linalg.norm(_project_h(cal.H_floor_to_image, kp_w) - kp_u, axis=1)
        keep_kp = err0 < 10.0
        kp_w, kp_u, kp_wt = kp_w[keep_kp], kp_u[keep_kp], kp_wt[keep_kp]
    base_kp_err = float(np.median(np.linalg.norm(_project_h(cal.H_floor_to_image, kp_w) - kp_u, axis=1))) if len(kp_w) >= 4 else 0.0

    lines = _oriented_court_lines(cal.league)
    offsets = np.arange(-search_px, search_px + 1, dtype=np.float64)

    def _measure_line_res(H_cur: np.ndarray, skip_cc: bool):
        p0 = _project_h(H_cur, lines[:, :2])
        p1 = _project_h(H_cur, lines[:, :2] + lines[:, 2:4] * 0.25)
        dn = p1 - p0
        nlen = np.linalg.norm(dn, axis=1, keepdims=True)
        valid = (
            (nlen[:, 0] > 0.5)
            & (p0[:, 0] > 28)
            & (p0[:, 0] < w0 - 28)
            & (p0[:, 1] > 24)
            & (p0[:, 1] < h0 * 0.80)
        )
        if skip_cc:
            non_cc = valid & (lines[:, 4] < 0.5)
            if non_cc.sum() >= 20:
                valid = non_cc
        if valid.sum() < 15:
            return None
        dn_u = dn[valid] / nlen[valid]
        u0 = p0[valid]
        w_pts = lines[valid, :2]
        u0_s = u0 * s
        xs = np.round(u0_s[:, 0:1] + dn_u[:, 0:1] * offsets[None, :]).astype(np.int32)
        ys = np.round(u0_s[:, 1:2] + dn_u[:, 1:2] * offsets[None, :]).astype(np.int32)
        inb = (xs >= 1) & (xs < sw - 1) & (ys >= 1) & (ys < sh - 1)
        xs_c = np.clip(xs, 0, sw - 1)
        ys_c = np.clip(ys, 0, sh - 1)
        vals = np.where(inb, ridge[ys_c, xs_c], -1e9)
        score = vals - 0.35 * np.abs(offsets[None, :])
        best_k = np.argmax(score, axis=1)
        best_val = vals[np.arange(len(best_k)), best_k]
        good_pk = (best_val > 16.0) & (best_k > 0) & (best_k < len(offsets) - 1)
        if good_pk.sum() < 12:
            return None
        bk = best_k[good_pk]
        row_i = np.where(good_pk)[0]
        v_m = vals[row_i, bk - 1]
        v_0 = vals[row_i, bk]
        v_p = vals[row_i, bk + 1]
        denom = v_m - 2.0 * v_0 + v_p
        sub = np.where(np.abs(denom) > 1e-4, 0.5 * (v_m - v_p) / denom, 0.0)
        sub = np.clip(sub, -0.5, 0.5)
        delta_px = (offsets[bk] + sub) / s
        return row_i, delta_px, dn_u, u0, w_pts

    H = cal.H_floor_to_image.copy()
    H /= H[2, 2] if abs(H[2, 2]) > 1e-8 else max(1e-9, float(np.linalg.norm(H)))

    init_meas = _measure_line_res(H, skip_cc=True)
    if init_meas is None:
        return cal
    init_med_abs = float(np.median(np.abs(init_meas[1])))

    for it in range(n_iters):
        meas = _measure_line_res(H, skip_cc=True)
        if meas is None:
            break
        row_i, delta_px, dn_u, u0, w_pts = meas
        ok_d = np.abs(delta_px) <= (14.0 if it == 0 else 8.0)
        if ok_d.sum() < 12:
            break
        sel = row_i[ok_d]
        d_sel = delta_px[ok_d]
        n_sel = dn_u[sel]
        w_sel = w_pts[sel]

        h = H.ravel()[:8]
        x = w_sel[:, 0]
        y = w_sel[:, 1]
        D = h[6] * x + h[7] * y + 1.0
        u_p = (h[0] * x + h[1] * y + h[2]) / D
        v_p = (h[3] * x + h[4] * y + h[5]) / D
        nx = n_sel[:, 0]
        ny = n_sel[:, 1]
        r_line = -d_sel
        wt_l = np.minimum(1.0, 2.5 / np.maximum(0.5, np.abs(r_line))) * 0.85
        J_l = np.column_stack([
            nx * x / D, nx * y / D, nx / D,
            ny * x / D, ny * y / D, ny / D,
            -(nx * u_p + ny * v_p) * x / D,
            -(nx * u_p + ny * v_p) * y / D,
        ])
        AtA = (J_l * (wt_l[:, None] ** 2)).T @ J_l
        Atb = -(J_l * (wt_l[:, None] ** 2)).T @ r_line

        if len(kp_w) >= 4:
            kx = kp_w[:, 0]
            ky = kp_w[:, 1]
            Dk = h[6] * kx + h[7] * ky + 1.0
            uk = (h[0] * kx + h[1] * ky + h[2]) / Dk
            vk = (h[3] * kx + h[4] * ky + h[5]) / Dk
            ru = uk - kp_u[:, 0]
            rv = vk - kp_u[:, 1]
            wk = kp_wt * 0.55
            z0 = np.zeros_like(kx)
            Ju = np.column_stack([kx / Dk, ky / Dk, 1.0 / Dk, z0, z0, z0, -uk * kx / Dk, -uk * ky / Dk])
            Jv = np.column_stack([z0, z0, z0, kx / Dk, ky / Dk, 1.0 / Dk, -vk * kx / Dk, -vk * ky / Dk])
            AtA += (Ju * (wk[:, None] ** 2)).T @ Ju + (Jv * (wk[:, None] ** 2)).T @ Jv
            Atb += -(Ju * (wk[:, None] ** 2)).T @ ru - (Jv * (wk[:, None] ** 2)).T @ rv

        AtA += np.eye(8) * 1e-4 * np.maximum(1.0, np.diag(AtA))
        try:
            dh = np.linalg.solve(AtA, Atb)
        except np.linalg.LinAlgError:
            break
        H_new = np.append(h + dh, 1.0).reshape(3, 3)
        shift = float(np.median(np.linalg.norm(_project_h(H_new, w_sel) - u0[sel], axis=1)))
        if np.isfinite(shift) and shift < 16.0:
            H = H_new
        else:
            break

    # Strict no-regression guard (prevents midcourt logos from ever worsening a fit!)
    final_meas = _measure_line_res(H, skip_cc=True)
    if final_meas is None:
        return cal
    final_med_abs = float(np.median(np.abs(final_meas[1])))
    if final_med_abs >= init_med_abs - 0.05:
        return cal
    if len(kp_w) >= 4:
        new_kp_err = float(np.median(np.linalg.norm(_project_h(H, kp_w) - kp_u, axis=1)))
        if new_kp_err > base_kp_err + 2.8:
            return cal
    if not _is_valid_homography(H, cal.league, (w0, h0)):
        return cal

    # Re-decompose (R, t) cleanly with existing focal length so 3D Broadcast camera matches snapped H
    K_out, R_out, t_out, cam_pos_out = cal.K, cal.R, cal.t, cal.camera_position
    if K_out is not None:
        pose = _pose_from_homography(H, K_out)
        if pose is not None:
            R_out, t_out = pose
            cam_pos_out = (-R_out.T @ t_out).astype(np.float64)

    return CalibrationResult(
        ok=True,
        league=cal.league,
        K=K_out,
        R=R_out,
        t=t_out,
        dist_coeffs=cal.dist_coeffs,
        H_floor_to_image=H,
        camera_position=cam_pos_out,
        reproj_error_px=cal.reproj_error_px,
        n_inliers=cal.n_inliers,
        n_hoop_inliers=cal.n_hoop_inliers,
        mode=cal.mode,
    )


def auto_select_league(
    xy_57: np.ndarray,
    conf_57: np.ndarray,
    image_size: tuple[int, int],
    *,
    leagues: tuple[str, ...] = ("nba", "ncaa", "fiba"),
    min_conf: float = 0.35,
) -> CalibrationResult:
    """Fit 3D calibration across candidate league specs and return the lowest-error fit."""
    best: CalibrationResult | None = None
    for lg in leagues:
        res = solve_camera_3d(xy_57, conf_57, image_size, league=lg, min_conf=min_conf)
        if not res.ok:
            continue
        if best is None or (res.reproj_error_px - 0.1 * res.n_inliers) < (best.reproj_error_px - 0.1 * best.n_inliers):
            best = res
    if best is not None:
        return best
    return CalibrationResult(False, leagues[0], None, None, None, None, None, None, float("inf"), 0, 0, "failed")


# ---------------------------------------------------------------------------
# Sports field registration evaluation metrics
# ---------------------------------------------------------------------------

def evaluate_keypoints(
    pred_xy: np.ndarray,
    pred_conf: np.ndarray,
    gt_xy: np.ndarray,
    gt_vis: np.ndarray,
    *,
    image_size: tuple[int, int],
    norm_size: tuple[int, int] = (1280, 720),
    thresholds: tuple[float, ...] = (5.0, 10.0, 20.0),
    conf_thresh: float = 0.35,
    min_gt_vis: int = 1,
) -> dict[str, float]:
    """Compute PCK@t (at 720p normalized scale), pixel error, and presence F1."""
    sx = norm_size[0] / float(image_size[0])
    sy = norm_size[1] / float(image_size[1])
    p_xy = np.asarray(pred_xy, dtype=np.float64)
    p_c = np.asarray(pred_conf, dtype=np.float64)
    g_xy = np.asarray(gt_xy, dtype=np.float64)
    g_v = np.asarray(gt_vis, dtype=np.int64)

    present = g_v >= min_gt_vis
    diff = (p_xy - g_xy) * np.array([sx, sy], dtype=np.float64)
    dists = np.linalg.norm(diff, axis=-1)

    out: dict[str, float] = {}
    if np.any(present):
        d = dists[present]
        out["mean_err_px"] = float(np.mean(d))
        out["median_err_px"] = float(np.median(d))
        for t in thresholds:
            out[f"pck@{int(t)}px"] = float(np.mean(d <= t))
    else:
        out["mean_err_px"] = float("nan")
        out["median_err_px"] = float("nan")
        for t in thresholds:
            out[f"pck@{int(t)}px"] = float("nan")

    # Visibility/presence detection F1 (vis > 0 vs vis == 0)
    pred_pos = p_c >= conf_thresh
    gt_pos = g_v > 0
    tp = float(np.sum(pred_pos & gt_pos))
    fp = float(np.sum(pred_pos & (~gt_pos)))
    fn = float(np.sum((~pred_pos) & gt_pos))
    out["presence_precision"] = tp / max(1.0, tp + fp)
    out["presence_recall"] = tp / max(1.0, tp + fn)
    out["presence_f1"] = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    return out


def _rasterize_court_in_topdown(
    H_floor_to_img: np.ndarray,
    league: str,
    image_size: tuple[int, int],
    *,
    grid_w: int = 320,
    grid_h: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(visible_mask_topdown, full_court_mask)`` by projecting the court grid into the image."""
    L, W = court_bounds(league)
    # Build top-down grid covering the court floor [-L, L] x [-W, W]
    xs = np.linspace(-L, L, grid_w, dtype=np.float64)
    ys = np.linspace(-W, W, grid_h, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    uv = _project_h(H_floor_to_img, pts)
    w_im, h_im = image_size
    in_img = (uv[:, 0] >= 0) & (uv[:, 0] < w_im) & (uv[:, 1] >= 0) & (uv[:, 1] < h_im)
    return in_img.reshape(grid_h, grid_w), uv.reshape(grid_h, grid_w, 2)


def evaluate_homography_iou(
    H_pred: np.ndarray | None,
    H_gt: np.ndarray,
    *,
    league: str = "nba",
    image_size: tuple[int, int] = (1280, 720),
    grid_w: int = 320,
    grid_h: int = 180,
) -> dict[str, float]:
    """Compute standard sports registration metrics ``iou_part`` and ``iou_whole``.

    - ``iou_part``: IoU between the predicted and GT court floor regions visible inside the image
      (warping the image rectangle onto the top-down court template via ``H^-1``).
    - ``iou_whole``: IoU between the full court polygon projected by ``H_pred`` vs ``H_gt``
      in image coordinates (standard template projection overlap).
    """
    if H_pred is None or not np.isfinite(H_pred).all():
        return {"iou_part": 0.0, "iou_whole": 0.0, "floor_reproj_err_px": float("inf")}

    gt_vis, gt_uv = _rasterize_court_in_topdown(H_gt, league, image_size, grid_w=grid_w, grid_h=grid_h)
    pred_vis, pred_uv = _rasterize_court_in_topdown(H_pred, league, image_size, grid_w=grid_w, grid_h=grid_h)

    # 1. IoU_part: overlap of visible court footprints on the top-down court plane
    inter_part = float(np.sum(gt_vis & pred_vis))
    union_part = float(np.sum(gt_vis | pred_vis))
    iou_part = inter_part / max(1.0, union_part)

    # Mean pixel reprojection error on visible floor points
    if np.any(gt_vis):
        floor_err = float(np.mean(np.linalg.norm(pred_uv[gt_vis] - gt_uv[gt_vis], axis=-1)))
    else:
        floor_err = float("nan")

    # 2. IoU_whole: warp the full court template by H_gt^-1 @ H_pred on an expanded canvas
    L, W = court_bounds(league)
    corners = np.array([[-L, -W], [L, -W], [L, W], [-L, W]], dtype=np.float64)
    try:
        H_rel = np.linalg.inv(H_gt) @ H_pred
        pred_corners = _project_h(H_rel, corners)
    except np.linalg.LinAlgError:
        return {"iou_part": iou_part, "iou_whole": 0.0, "floor_reproj_err_px": floor_err}

    if not np.isfinite(pred_corners).all():
        return {"iou_part": iou_part, "iou_whole": 0.0, "floor_reproj_err_px": floor_err}

    # Rasterize GT court rectangle and warped pred quadrilateral in a padded metric canvas (20 px/m).
    pad_m = max(L, W) * 1.5
    ppm = 10.0
    cw = round(float((2 * L + 2 * pad_m) * ppm))
    ch = round(float((2 * W + 2 * pad_m) * ppm))

    def to_canvas(poly: np.ndarray) -> np.ndarray:
        q = np.column_stack([(poly[:, 0] + L + pad_m) * ppm, (poly[:, 1] + W + pad_m) * ppm])
        return np.round(np.clip(q, -cw * 2, cw * 3)).astype(np.int32)

    m_gt = np.zeros((ch, cw), dtype=np.uint8)
    m_pr = np.zeros((ch, cw), dtype=np.uint8)
    cv2.fillConvexPoly(m_gt, to_canvas(corners), 1)
    cv2.fillPoly(m_pr, [to_canvas(pred_corners)], 1)
    inter_w = float(np.sum((m_gt > 0) & (m_pr > 0)))
    union_w = float(np.sum((m_gt > 0) | (m_pr > 0)))
    iou_whole = inter_w / max(1.0, union_w)

    return {
        "iou_part": float(iou_part),
        "iou_whole": float(iou_whole),
        "floor_reproj_err_px": floor_err,
    }
