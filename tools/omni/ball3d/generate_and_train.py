"""Generate physics-exact 3D ball sequences from sim2rim/sim and train Ball3DLifterNet.

Runs across all CPU cores (ideal for Colab high-RAM CPU!) to:
  1. Simulate diverse 5v5 basketball plays (shots, passes, dribbles, rim bounces, rebounds)
     plus high-arc synthetic shot/pass drills so flight arcs are richly represented.
  2. Train Causal Dilated TCN + Causal Self-Attention with on-the-fly randomized NBA broadcast
     cameras, focal lengths, 2D pixel noise, occlusion dropouts, player jitter, and mixed FPS.
  3. Supervise directly on canonical normalized court (x, y, z) through BOTH the calibrated ray
     (C + lam * d) AND direct occluded prediction + 3D velocity consistency + flight state.
  4. Evaluate metric 3D error (m) per ball state on held-out simulated games and export FP32 ONNX.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .features import (
    FEATURE_DIM,
    NBA_HALF_L,
    NBA_HALF_W,
    NBA_RIM_X,
    NBA_RIM_Z,
    SEQ_LEN,
    STATE_NAMES,
    Z_SCALE,
    build_frame_features,
    make_broadcast_camera_sequence,
)
from .model import Ball3DLifterNet

G_ACC = 9.81


def _classify_clip_states(frames: list[dict], events: list[dict]) -> np.ndarray:
    """Assign exact 4-class ball state per frame: 0=held, 1=pass, 2=shot, 3=loose/rim."""
    n = len(frames)
    states = np.zeros(n, dtype=np.int64)
    # Build frame-indexed flight intent from events (pass vs shot)
    cur_mode = 1
    ev_by_f: dict[int, list[str]] = {}
    for ev in events:
        f = int(ev.get("frame", -1))
        t = str(ev.get("type", ""))
        ev_by_f.setdefault(f, []).append(t)

    for i, fr in enumerate(frames):
        for et in ev_by_f.get(i, ()):
            if "shot" in et or "layup" in et or "dunk" in et or "free_throw" in et or "floater" in et or "hook" in et:
                cur_mode = 2
            elif "pass" in et:
                cur_mode = 1
            elif "rim" in et or "rebound" in et or "steal" in et or "block" in et or "deflect" in et:
                cur_mode = 3
        bs = str(fr.get("ball_state", "held"))
        if bs == "held":
            states[i] = 0
        elif bs == "loose":
            states[i] = 3
        else:
            # 'flight': disambiguate shot vs pass via event mode or arc apex / rim heading
            vz = float(fr["ball_vel"][2])
            bz = float(fr["ball_pos"][2])
            if cur_mode == 2 or bz > 3.15 or vz > 5.0:
                states[i] = 2
            elif cur_mode == 3:
                states[i] = 3
            else:
                states[i] = 1
    return states


def _sim_one_clip(args: tuple[int, float, str]) -> dict | None:
    seed, duration, defense = args
    try:
        from sim2rim.sim import simulate
        res = simulate(seed=seed, duration=duration, fps=30.0, defense=defense)
    except Exception:  # noqa: BLE001 - one failed simulation must not stop the pool
        return None
    frames = res.get("frames") or []
    people = res.get("people") or []
    events = res.get("events") or []
    if len(frames) < SEQ_LEN + 8:
        return None

    # Keep only the 10 active players (exclude refs for player anchors, matching viewer!)
    player_ids = [i for i, p in enumerate(people) if p.get("kind", "player") == "player"][:10]
    heights = np.array([float(people[i].get("height", 1.98)) for i in player_ids], dtype=np.float32)

    n = len(frames)
    ball_xyz = np.zeros((n, 3), dtype=np.float32)
    ball_vel = np.zeros((n, 3), dtype=np.float32)
    players_xy = np.zeros((n, len(player_ids), 2), dtype=np.float32)
    holders = np.full(n, -1, dtype=np.int32)
    pid_to_local = {pid: idx for idx, pid in enumerate(player_ids)}

    for i, fr in enumerate(frames):
        ball_xyz[i] = fr["ball_pos"]
        ball_vel[i] = fr["ball_vel"]
        pos = fr["pos"]
        for li, pid in enumerate(player_ids):
            players_xy[i, li] = pos[pid]
        bh = fr.get("ball_holder")
        if bh is not None and bh in pid_to_local:
            holders[i] = pid_to_local[bh]

    states = _classify_clip_states(frames, events)
    return {
        "seed": seed,
        "ball_xyz": ball_xyz,
        "ball_vel": ball_vel,
        "players_xy": players_xy,
        "heights": heights,
        "holders": holders,
        "states": states,
        "fps": 30.0,
    }


def _make_synthetic_flight_clip(seed: int) -> dict:
    """Pure physics high-arc 3pt shot / skip-pass / lob / bounce-pass / rim-rebound drill.

    Guarantees rich coverage of high-arcing shots (z up to 5.6m!), long cross-court skip passes,
    and bounce passes with realistic 10-player positioning around the court.
    """
    rng = np.random.default_rng(seed)
    n = 120  # 4.0 seconds @ 30fps
    fps = 30.0
    dt = 1.0 / fps

    # Place 10 players moving smoothly on the active half-court
    attack_side = 1.0 if rng.random() < 0.5 else -1.0
    rim = np.array([attack_side * NBA_RIM_X, 0.0, NBA_RIM_Z], dtype=np.float64)
    p0 = np.zeros((10, 2), dtype=np.float64)
    pv = rng.uniform(-1.6, 1.6, size=(10, 2))
    for k in range(10):
        px = attack_side * rng.uniform(0.5, 13.0) if rng.random() < 0.85 else rng.uniform(-12.0, 12.0)
        py = rng.uniform(-6.8, 6.8)
        p0[k] = [px, py]
    heights = rng.uniform(1.86, 2.13, size=(10,)).astype(np.float32)

    players_xy = np.zeros((n, 10, 2), dtype=np.float32)
    cur_p = p0.copy()
    for i in range(n):
        players_xy[i] = cur_p
        cur_p = cur_p + pv * dt
        cur_p[:, 0] = np.clip(cur_p[:, 0], -NBA_HALF_L + 0.4, NBA_HALF_L - 0.4)
        cur_p[:, 1] = np.clip(cur_p[:, 1], -NBA_HALF_W + 0.4, NBA_HALF_W - 0.4)

    ball_xyz = np.zeros((n, 3), dtype=np.float32)
    ball_vel = np.zeros((n, 3), dtype=np.float32)
    holders = np.full(n, -1, dtype=np.int32)
    states = np.zeros(n, dtype=np.int64)

    drill = int(rng.integers(0, 3))  # 0=3pt/midrange shot + rim bounce, 1=skip pass + shot, 2=multi-pass + dribble
    t_rel1 = int(rng.integers(12, 26))

    if drill == 0:
        # Shooter holds/dribbles -> shoots high-arc 3pt/midrange to rim -> rim bounce/swish -> rebound!
        shooter = 0
        # Put shooter on perimeter or wing
        ang = rng.uniform(-1.35, 1.35)
        dist = rng.uniform(5.5, 8.6)
        sx = np.clip(rim[0] - attack_side * dist * math.cos(ang), -NBA_HALF_L + 0.8, NBA_HALF_L - 0.8)
        sy = np.clip(dist * math.sin(ang), -NBA_HALF_W + 0.6, NBA_HALF_W - 0.6)
        players_xy[:, shooter, 0] = sx + np.linspace(0, rng.uniform(-0.4, 0.4), n)
        players_xy[:, shooter, 1] = sy + np.linspace(0, rng.uniform(-0.4, 0.4), n)

        rel_pos = np.array([players_xy[t_rel1, shooter, 0], players_xy[t_rel1, shooter, 1], float(heights[shooter]) + 0.25])
        flight_s = float(rng.uniform(0.95, 1.45))
        t_rim = min(n - 20, t_rel1 + int(round(flight_s * fps)))
        T = (t_rim - t_rel1) * dt
        tgt_rim = rim + rng.normal(0.0, 0.14, size=3)
        v0 = (tgt_rim - rel_pos) / T
        v0[2] = (tgt_rim[2] - rel_pos[2] + 0.5 * G_ACC * T * T) / T

        # Pre-release hold/dribble
        for i in range(t_rel1):
            holders[i] = shooter
            states[i] = 0
            dz_drib = 0.55 + 0.45 * abs(math.sin(i * 0.28)) if i < t_rel1 - 6 else (1.1 + (i - (t_rel1 - 6)) * 0.18)
            ball_xyz[i] = [players_xy[i, shooter, 0], players_xy[i, shooter, 1], min(rel_pos[2], dz_drib)]
        # Shot arc
        for i in range(t_rel1, t_rim + 1):
            tau = (i - t_rel1) * dt
            states[i] = 2
            ball_xyz[i] = [
                rel_pos[0] + v0[0] * tau,
                rel_pos[1] + v0[1] * tau,
                max(0.12, rel_pos[2] + v0[2] * tau - 0.5 * G_ACC * tau * tau),
            ]
            ball_vel[i] = [v0[0], v0[1], v0[2] - G_ACC * tau]
        # Post-rim swish or rebound bounce
        if rng.random() < 0.45:
            # Swish down through net
            rb_v = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), -2.2])
        else:
            # Missed shot rim carom
            rb_v = np.array([-attack_side * rng.uniform(1.5, 4.5), rng.uniform(-3.0, 3.0), rng.uniform(2.0, 4.2)])
        cur_b = ball_xyz[t_rim].astype(np.float64).copy()
        cur_v = rb_v.copy()
        for i in range(t_rim + 1, n):
            states[i] = 3
            cur_v[2] -= G_ACC * dt
            cur_b = cur_b + cur_v * dt
            if cur_b[2] < 0.12:
                cur_b[2] = 0.12
                cur_v[2] = abs(cur_v[2]) * 0.68
                cur_v[:2] *= 0.85
            cur_b[0] = np.clip(cur_b[0], -NBA_HALF_L, NBA_HALF_L)
            cur_b[1] = np.clip(cur_b[1], -NBA_HALF_W, NBA_HALF_W)
            ball_xyz[i] = cur_b
            ball_vel[i] = cur_v
    else:
        # Cross-court skip pass / lob / bounce pass between players 0 -> 1 -> 2 (and optional shot!)
        seq_holders = [0, 1, 2]
        # Spread players 0, 1, 2 nicely across the half-court
        players_xy[:, 0, 0] = attack_side * rng.uniform(1.0, 6.0)
        players_xy[:, 0, 1] = rng.uniform(-6.5, -1.5)
        players_xy[:, 1, 0] = attack_side * rng.uniform(6.0, 12.5)
        players_xy[:, 1, 1] = rng.uniform(1.5, 6.5)
        players_xy[:, 2, 0] = attack_side * rng.uniform(4.5, 11.0)
        players_xy[:, 2, 1] = rng.uniform(-5.5, 5.5)

        cur_i = 0
        for leg in range(2):
            src_p = seq_holders[leg]
            dst_p = seq_holders[leg + 1]
            hold_len = int(rng.integers(12, 22))
            t_start = cur_i
            t_pass = min(n - 25, t_start + hold_len)
            for i in range(t_start, t_pass):
                holders[i] = src_p
                states[i] = 0
                ball_xyz[i] = [players_xy[i, src_p, 0], players_xy[i, src_p, 1], 1.15 + 0.12 * math.sin(i * 0.4)]
            pass_s = float(rng.uniform(0.45, 0.95))
            t_catch = min(n - 8, t_pass + int(round(pass_s * fps)))
            T = max(dt, (t_catch - t_pass) * dt)
            p_src = np.array([players_xy[t_pass, src_p, 0], players_xy[t_pass, src_p, 1], float(rng.uniform(1.2, 2.0))])
            p_dst = np.array([players_xy[t_catch, dst_p, 0], players_xy[t_catch, dst_p, 1], float(rng.uniform(1.1, 2.1))])
            is_bounce = rng.random() < 0.25
            if is_bounce:
                # Two-segment bounce pass touching z=0.12m at 60% of the way
                t_mid = t_pass + max(3, int((t_catch - t_pass) * 0.6))
                p_mid = p_src * 0.4 + p_dst * 0.6
                p_mid[2] = 0.12
                for a_t, b_t, pa, pb in ((t_pass, t_mid, p_src, p_mid), (t_mid, t_catch, p_mid, p_dst)):
                    Ts = max(dt, (b_t - a_t) * dt)
                    vs = (pb - pa) / Ts
                    vs[2] = (pb[2] - pa[2] + 0.5 * G_ACC * Ts * Ts) / Ts
                    for i in range(a_t, b_t + 1):
                        tau = (i - a_t) * dt
                        states[i] = 1
                        ball_xyz[i] = [pa[0] + vs[0] * tau, pa[1] + vs[1] * tau, max(0.12, pa[2] + vs[2] * tau - 0.5 * G_ACC * tau * tau)]
                        ball_vel[i] = [vs[0], vs[1], vs[2] - G_ACC * tau]
            else:
                # Chest or lob pass (higher arc for lobs!)
                v0 = (p_dst - p_src) / T
                v0[2] = (p_dst[2] - p_src[2] + 0.5 * G_ACC * T * T) / T
                for i in range(t_pass, t_catch + 1):
                    tau = (i - t_pass) * dt
                    states[i] = 1
                    ball_xyz[i] = [p_src[0] + v0[0] * tau, p_src[1] + v0[1] * tau, max(0.12, p_src[2] + v0[2] * tau - 0.5 * G_ACC * tau * tau)]
                    ball_vel[i] = [v0[0], v0[1], v0[2] - G_ACC * tau]
            cur_i = t_catch + 1
        # Fill remaining frames: for drill==2, receiver immediately shoots a high-arc 3-pointer!
        if drill == 2 and cur_i < n - 36:
            shooter = 2
            t_hold_end = min(n - 30, cur_i + int(rng.integers(5, 11)))
            for i in range(cur_i, t_hold_end):
                holders[i] = shooter
                states[i] = 0
                ball_xyz[i] = [players_xy[i, shooter, 0], players_xy[i, shooter, 1], 1.35 + (i - cur_i) * 0.12]
            rel_pos = np.array([players_xy[t_hold_end, shooter, 0], players_xy[t_hold_end, shooter, 1], float(heights[shooter]) + 0.25])
            flight_s = float(rng.uniform(0.90, 1.35))
            t_rim = min(n - 6, t_hold_end + int(round(flight_s * fps)))
            T = max(dt, (t_rim - t_hold_end) * dt)
            tgt_rim = rim + rng.normal(0.0, 0.14, size=3)
            v0 = (tgt_rim - rel_pos) / T
            v0[2] = (tgt_rim[2] - rel_pos[2] + 0.5 * G_ACC * T * T) / T
            for i in range(t_hold_end, t_rim + 1):
                tau = (i - t_hold_end) * dt
                states[i] = 2
                ball_xyz[i] = [rel_pos[0] + v0[0] * tau, rel_pos[1] + v0[1] * tau, max(0.12, rel_pos[2] + v0[2] * tau - 0.5 * G_ACC * tau * tau)]
                ball_vel[i] = [v0[0], v0[1], v0[2] - G_ACC * tau]
            cur_b = ball_xyz[t_rim].astype(np.float64).copy()
            cur_v = np.array([-attack_side * rng.uniform(0.8, 3.2), rng.uniform(-2.2, 2.2), rng.uniform(-1.5, 3.2)])
            for i in range(t_rim + 1, n):
                states[i] = 3
                cur_v[2] -= G_ACC * dt
                cur_b = cur_b + cur_v * dt
                if cur_b[2] < 0.12:
                    cur_b[2] = 0.12
                    cur_v[2] = abs(cur_v[2]) * 0.65
                cur_b[0] = np.clip(cur_b[0], -NBA_HALF_L, NBA_HALF_L)
                cur_b[1] = np.clip(cur_b[1], -NBA_HALF_W, NBA_HALF_W)
                ball_xyz[i] = cur_b
                ball_vel[i] = cur_v
        else:
            for i in range(cur_i, n):
                holders[i] = 2
                states[i] = 0
                ball_xyz[i] = [players_xy[i, 2, 0], players_xy[i, 2, 1], 1.15]

    # Recompute clean finite-diff velocities for held frames
    for i in range(1, n):
        if states[i] == 0:
            ball_vel[i] = (ball_xyz[i] - ball_xyz[i - 1]) / dt

    return {
        "seed": seed,
        "ball_xyz": ball_xyz,
        "ball_vel": ball_vel,
        "players_xy": players_xy,
        "heights": heights,
        "holders": holders,
        "states": states,
        "fps": fps,
    }


def generate_clips(n_sim_clips: int, n_drill_clips: int, duration: float, workers: int) -> list[dict]:
    t0 = time.time()
    tasks = [(1000 + i, duration, "man" if i % 3 != 0 else "zone") for i in range(n_sim_clips)]
    clips: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_sim_one_clip, tasks)):
            if res is not None:
                clips.append(res)
            if (i + 1) % 50 == 0 or (i + 1) == len(tasks):
                print(f"[gen] sim clips {i+1}/{len(tasks)} ({len(clips)} ok) in {time.time()-t0:.1f}s", flush=True)

    for j in range(n_drill_clips):
        clips.append(_make_synthetic_flight_clip(500000 + j))
    total_f = sum(len(c["ball_xyz"]) for c in clips)
    state_counts = np.zeros(4, dtype=np.int64)
    for c in clips:
        for s in range(4):
            state_counts[s] += int(np.sum(c["states"] == s))
    print(
        f"[gen] total={len(clips)} clips, {total_f:,} frames in {time.time()-t0:.1f}s | "
        f"states: held={state_counts[0]:,} pass={state_counts[1]:,} shot={state_counts[2]:,} loose={state_counts[3]:,}",
        flush=True,
    )
    return clips


class Ball3DSequenceDataset(Dataset):
    """On-the-fly camera-randomized, noise-injected 3D ball lifting dataset."""

    def __init__(
        self,
        clips: list[dict],
        samples_per_epoch: int,
        *,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.clips = clips
        self.samples_per_epoch = samples_per_epoch
        self.augment = augment
        self.seed = seed
        # Pre-index flight-rich start offsets so shots & passes are sampled heavily!
        self.flight_windows: list[tuple[int, int]] = []
        self.all_windows: list[tuple[int, int]] = []
        for ci, c in enumerate(clips):
            n = len(c["ball_xyz"])
            st = c["states"]
            for end in range(SEQ_LEN, n, 4):
                self.all_windows.append((ci, end))
                if np.any(st[end - SEQ_LEN : end] > 0):
                    self.flight_windows.append((ci, end))

    def __len__(self) -> int:
        return self.samples_per_epoch if self.augment else min(len(self.all_windows), self.samples_per_epoch)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 1009 + (int(time.time_ns() & 0xFFFF) if self.augment else 0))

        # Balance sampling: 65% windows containing flight (pass/shot/rim), 35% any window
        if self.flight_windows and (not self.augment or rng.random() < 0.65):
            ci, end_idx = self.flight_windows[int(rng.integers(0, len(self.flight_windows)))] if self.augment else self.flight_windows[idx % len(self.flight_windows)]
        else:
            ci, end_idx = self.all_windows[int(rng.integers(0, len(self.all_windows)))] if self.augment else self.all_windows[idx % len(self.all_windows)]

        clip = self.clips[ci]
        # Sample frame stride (1=30fps, 2=15fps, 3=10fps) so model handles any live WebGPU FPS seamlessly!
        stride = int(rng.choice([1, 1, 1, 2, 3])) if self.augment else 1
        span = SEQ_LEN * stride
        start_idx = end_idx - span
        if start_idx < 0:
            stride = 1
            start_idx = max(0, end_idx - SEQ_LEN)
        idxs = np.arange(start_idx, start_idx + SEQ_LEN * stride, stride)
        idxs = np.clip(idxs, 0, len(clip["ball_xyz"]) - 1)

        ball_xyz = clip["ball_xyz"][idxs].astype(np.float64).copy()
        ball_vel = clip["ball_vel"][idxs].astype(np.float64).copy()
        players_xy = clip["players_xy"][idxs].astype(np.float64).copy()
        heights = clip["heights"].astype(np.float64).copy()
        holders = clip["holders"][idxs].copy()
        states = clip["states"][idxs].copy()
        dt_base = stride / float(clip["fps"])

        # Random X/Y court mirror augmentation (4x geometric symmetry!)
        if self.augment and rng.random() < 0.5:
            ball_xyz[:, 0] *= -1.0
            ball_vel[:, 0] *= -1.0
            players_xy[:, :, 0] *= -1.0
        if self.augment and rng.random() < 0.5:
            ball_xyz[:, 1] *= -1.0
            ball_vel[:, 1] *= -1.0
            players_xy[:, :, 1] *= -1.0

        # Generate realistic NBA broadcast camera for this window
        img_w, img_h = 1280.0, 720.0
        cam_pos, R_seq, f_seq = make_broadcast_camera_sequence(ball_xyz, rng, img_w, img_h)

        # Simulate realistic camera calibration noise (focal +-2.5%, cam_pos +-0.35m, slight rotation noise)
        cam_pos_obs = cam_pos.copy()
        R_obs = R_seq.copy()
        f_obs = f_seq.copy()
        if self.augment:
            pos_bias = rng.normal(0.0, 0.30, size=(1, 3))
            pos_jit = rng.normal(0.0, 0.08, size=(SEQ_LEN, 3))
            cam_pos_obs = cam_pos + pos_bias + pos_jit
            cam_pos_obs[:, 2] = np.clip(cam_pos_obs[:, 2], 4.0, 25.0)
            f_obs = f_seq * float(rng.uniform(0.97, 1.03))

        # Generate realistic occlusion bursts + random single-frame dropouts
        vis = np.ones(SEQ_LEN, dtype=np.float32)
        if self.augment:
            drop_rate = float(rng.uniform(0.05, 0.22))
            vis[rng.random(SEQ_LEN) < drop_rate] = 0.0
            # Occasional 3..10 frame occlusion burst (simulating ball hidden behind player/screen!)
            if rng.random() < 0.35:
                b_len = int(rng.integers(3, 11))
                b_start = int(rng.integers(4, max(5, SEQ_LEN - b_len + 1)))
                vis[b_start : b_start + b_len] = 0.0
        else:
            # Fixed reproducible 10% dropout in validation
            vis[rng.random(SEQ_LEN) < 0.10] = 0.0

        feats = np.zeros((SEQ_LEN, FEATURE_DIM), dtype=np.float32)
        ray_dirs = np.zeros((SEQ_LEN, 3), dtype=np.float32)
        cam_norm_seq = np.zeros((SEQ_LEN, 1), dtype=np.float32)
        cam_pos_out = cam_pos_obs.astype(np.float32)

        last_xy = None
        for t in range(SEQ_LEN):
            # Project GT ball into camera image, inject realistic 2D pixel noise, then back-project noisy ray!
            rel = ball_xyz[t] - cam_pos[t]
            xc, yc, zc = R_seq[t] @ rel
            ray_d = None
            b_conf = 0.0
            b_cons = 0.0
            if vis[t] > 0.5 and zc > 0.8:
                u = f_seq[t] * (xc / zc) + img_w * 0.5
                v = f_seq[t] * (yc / zc) + img_h * 0.5
                # Check inside broadcast frame
                if -40 <= u <= img_w + 40 and -40 <= v <= img_h + 40:
                    if self.augment:
                        # Realistic Omni v8 2D noise (~2.5px std, occasional 5% blur spike)
                        sig = 8.0 if rng.random() < 0.05 else 2.5
                        u += float(rng.normal(0.0, sig))
                        v += float(rng.normal(0.0, sig))
                    else:
                        u += float(rng.normal(0.0, 2.0))
                        v += float(rng.normal(0.0, 2.0))
                    # Back-project through OBSERVED (noisy) camera to get world unit ray direction!
                    ray_c = np.array([(u - img_w * 0.5) / f_obs[t], (v - img_h * 0.5) / f_obs[t], 1.0], dtype=np.float64)
                    ray_w = R_obs[t].T @ ray_c
                    ray_w /= max(1e-8, float(np.linalg.norm(ray_w)))
                    ray_d = ray_w
                    ray_dirs[t] = ray_w.astype(np.float32)
                    b_conf = float(rng.uniform(0.45, 0.96)) if self.augment else 0.82
                    b_cons = 1.0 if (not self.augment or rng.random() < 0.65) else 0.0
                    # Rough floor track hint for occluded sorting
                    if ray_w[2] < -1e-4:
                        lam_h = (1.5 - cam_pos_obs[t, 2]) / ray_w[2]
                        if 1.0 < lam_h < 90.0:
                            last_xy = (float(cam_pos_obs[t, 0] + lam_h * ray_w[0]), float(cam_pos_obs[t, 1] + lam_h * ray_w[1]))
                else:
                    vis[t] = 0.0
            else:
                vis[t] = 0.0

            # Build noisy active players list matching real Omni v8 detections
            n_pl = players_xy.shape[1]
            pl_list: list[tuple[float, float, float, float]] = []
            h_idx = int(holders[t])
            for p_i in range(n_pl):
                # Occasional player detection dropout (10%)
                if self.augment and rng.random() < 0.10:
                    continue
                px = float(players_xy[t, p_i, 0] + (rng.normal(0.0, 0.25) if self.augment else rng.normal(0.0, 0.15)))
                py = float(players_xy[t, p_i, 1] + (rng.normal(0.0, 0.25) if self.augment else rng.normal(0.0, 0.15)))
                ph = float(heights[p_i])
                if p_i == h_idx and states[t] == 0:
                    hconf = float(rng.uniform(0.28, 0.88)) if self.augment else 0.65
                else:
                    hconf = float(rng.uniform(0.0, 0.14)) if (self.augment and rng.random() < 0.25) else 0.02
                pl_list.append((px, py, ph, hconf))

            dt_t = dt_base * (float(rng.uniform(0.85, 1.15)) if self.augment else 1.0)
            feats[t] = build_frame_features(
                cam_pos_obs[t],
                ray_d,
                float(vis[t]),
                b_conf,
                b_cons,
                dt_t,
                pl_list,
                last_xy=last_xy,
            )
            cam_norm_seq[t, 0] = float(np.linalg.norm(cam_pos_obs[t]))

        gt_xyz_norm = np.stack([
            ball_xyz[:, 0] / NBA_HALF_L,
            ball_xyz[:, 1] / NBA_HALF_W,
            ball_xyz[:, 2] / Z_SCALE,
        ], axis=-1).astype(np.float32)

        return {
            "feats": torch.from_numpy(feats),
            "cam_pos": torch.from_numpy(cam_pos_out),
            "cam_norm": torch.from_numpy(cam_norm_seq),
            "ray_dir": torch.from_numpy(ray_dirs),
            "vis": torch.from_numpy(vis),
            "gt_xyz": torch.from_numpy(ball_xyz.astype(np.float32)),
            "gt_xyz_norm": torch.from_numpy(gt_xyz_norm),
            "gt_vel": torch.from_numpy(ball_vel.astype(np.float32)),
            "gt_state": torch.from_numpy(states.astype(np.int64)),
            "dt": torch.tensor(dt_base, dtype=torch.float32),
        }


def compute_loss(model: Ball3DLifterNet, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    feats = batch["feats"]
    cam_pos = batch["cam_pos"]      # [B, T, 3]
    cam_norm = batch["cam_norm"]    # [B, T, 1]
    ray_dir = batch["ray_dir"]      # [B, T, 3]
    vis = batch["vis"]              # [B, T]
    gt_xyz = batch["gt_xyz"]        # [B, T, 3] meters
    gt_xyz_norm = batch["gt_xyz_norm"]
    gt_state = batch["gt_state"]    # [B, T]

    lam_ratio, xyz_direct, state_logits = model(feats)
    lam_m = lam_ratio * cam_norm    # [B, T, 1] meters
    p_ray = cam_pos + lam_m * ray_dir  # [B, T, 3] meters

    norm_scale = torch.tensor([NBA_HALF_L, NBA_HALF_W, Z_SCALE], device=feats.device, dtype=feats.dtype)
    p_ray_norm = p_ray / norm_scale

    # Upweight flight frames (pass=1, shot=2, loose=3) 2.5x so high-arc shots & passes are razor sharp!
    flight_w = torch.where(gt_state > 0, 2.5, 1.0).unsqueeze(-1)  # [B, T, 1]
    # Extra emphasis on the causal tail (last 8 frames, matching live inference at t = T-1!)
    t_weights = torch.linspace(0.6, 1.5, feats.shape[1], device=feats.device).view(1, -1, 1)
    w_all = flight_w * t_weights

    # 1. Ray-projected 3D loss on visible frames (directly supervises normalized court x,y,z through ray!)
    vis_mask = vis.unsqueeze(-1)
    ray_err = F.smooth_l1_loss(p_ray_norm, gt_xyz_norm, beta=0.04, reduction="none")
    # Extra 1.8x weight on Z elevation error!
    axis_w = torch.tensor([1.0, 1.0, 1.8], device=feats.device).view(1, 1, 3)
    l_ray = (ray_err * axis_w * w_all * vis_mask).sum() / (vis_mask.sum() * 3.0 + 1e-6)

    # 2. Direct normalized court (x, y, z) loss on ALL frames (essential for occluded frames!)
    dir_err = F.smooth_l1_loss(xyz_direct, gt_xyz_norm, beta=0.05, reduction="none")
    l_dir = (dir_err * axis_w * w_all).sum() / (w_all.sum() * 3.0 + 1e-6)

    # 3. Fused 3D trajectory smoothness / velocity loss (prevents frame-to-frame Z jitter!)
    p_fused = torch.where(vis_mask > 0.5, p_ray, xyz_direct * norm_scale)
    dp_pred = p_fused[:, 1:] - p_fused[:, :-1]
    dp_gt = gt_xyz[:, 1:] - gt_xyz[:, :-1]
    l_vel = F.smooth_l1_loss(dp_pred / norm_scale, dp_gt / norm_scale, beta=0.03)

    # 4. State classification loss (held / pass / shot / loose)
    l_state = F.cross_entropy(state_logits.reshape(-1, 4), gt_state.reshape(-1))

    loss = 2.5 * l_ray + 1.2 * l_dir + 1.0 * l_vel + 0.15 * l_state
    return loss, {
        "loss": float(loss.item()),
        "ray": float(l_ray.item()),
        "dir": float(l_dir.item()),
        "vel": float(l_vel.item()),
        "state": float(l_state.item()),
    }


@torch.no_grad()
def evaluate(model: Ball3DLifterNet, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    norm_scale = torch.tensor([NBA_HALF_L, NBA_HALF_W, Z_SCALE], device=device)
    err_3d_all, err_z_all = [], []
    err_by_state: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    z_by_state: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    occ_3d: list[float] = []
    state_ok, state_tot = 0, 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        lam_ratio, xyz_direct, state_logits = model(batch["feats"])
        p_ray = batch["cam_pos"] + (lam_ratio * batch["cam_norm"]) * batch["ray_dir"]
        p_dir = xyz_direct * norm_scale
        vis = batch["vis"]
        p_fused = torch.where(vis.unsqueeze(-1) > 0.5, p_ray, p_dir)

        # Evaluate at the causal endpoint t = T - 1 (exact live streaming behavior!)
        pred_last = p_fused[:, -1]       # [B, 3]
        gt_last = batch["gt_xyz"][:, -1] # [B, 3]
        st_last = batch["gt_state"][:, -1]
        vis_last = vis[:, -1]
        st_pred = state_logits[:, -1].argmax(dim=-1)

        d3 = torch.linalg.norm(pred_last - gt_last, dim=-1).cpu().numpy()
        dz = torch.abs(pred_last[:, 2] - gt_last[:, 2]).cpu().numpy()
        st_np = st_last.cpu().numpy()
        vis_np = vis_last.cpu().numpy()

        state_ok += int((st_pred == st_last).sum().item())
        state_tot += int(st_last.numel())

        for i in range(len(d3)):
            err_3d_all.append(float(d3[i]))
            err_z_all.append(float(dz[i]))
            s = int(st_np[i])
            err_by_state[s].append(float(d3[i]))
            z_by_state[s].append(float(dz[i]))
            if vis_np[i] < 0.5:
                occ_3d.append(float(d3[i]))

    out = {
        "mae_3d_m": float(np.mean(err_3d_all)) if err_3d_all else 99.0,
        "med_3d_m": float(np.median(err_3d_all)) if err_3d_all else 99.0,
        "mae_z_m": float(np.mean(err_z_all)) if err_z_all else 99.0,
        "occ_3d_m": float(np.mean(occ_3d)) if occ_3d else 0.0,
        "state_acc": state_ok / max(1, state_tot),
    }
    for s, name in enumerate(STATE_NAMES):
        out[f"{name}_3d_m"] = float(np.mean(err_by_state[s])) if err_by_state[s] else 0.0
        out[f"{name}_z_m"] = float(np.mean(z_by_state[s])) if z_by_state[s] else 0.0
    return out


def export_onnx(model: Ball3DLifterNet, out_path: Path) -> None:
    model.eval().cpu()
    dummy = torch.zeros(1, SEQ_LEN, FEATURE_DIM, dtype=torch.float32)
    try:
        torch.onnx.export(
            model,
            (dummy,),
            str(out_path),
            input_names=["seq_feats"],
            output_names=["lam_ratio", "xyz_direct", "state_logits"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model,
            (dummy,),
            str(out_path),
            input_names=["seq_feats"],
            output_names=["lam_ratio", "xyz_direct", "state_logits"],
            opset_version=17,
            do_constant_folding=True,
        )
    try:
        import onnx
        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
    except Exception as e:  # noqa: BLE001 - the check is advisory and onnx is optional
        print(f"[export] onnx.checker warning: {e}", flush=True)
    print(f"[export] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-clips", type=int, default=320)
    ap.add_argument("--drill-clips", type=int, default=320)
    ap.add_argument("--duration", type=float, default=18.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4)))
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--samples-per-epoch", type=int, default=24000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--hidden-dim", type=int, default=80)
    ap.add_argument("--out-dir", type=str, default="out/ball3d_lifter")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ball3d] device={device} cpus={os.cpu_count()} torch={torch.__version__}", flush=True)

    clips = generate_clips(args.sim_clips, args.drill_clips, args.duration, args.workers)
    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(clips))
    n_val = max(2, min(len(clips) // 5, int(len(clips) * 0.12)))
    val_clips = [clips[i] for i in perm[:n_val]]
    train_clips = [clips[i] for i in perm[n_val:]]
    print(f"[split] train={len(train_clips)} clips, val={len(val_clips)} clips", flush=True)

    train_ds = Ball3DSequenceDataset(train_clips, args.samples_per_epoch, augment=True, seed=101)
    val_ds = Ball3DSequenceDataset(val_clips, 4096, augment=False, seed=999)
    n_cpu = os.cpu_count() or 4
    num_dl_workers = min(4, max(2, n_cpu // 2))
    # Prevent OpenMP thread oversubscription between DataLoader workers and PyTorch CPU kernels
    torch.set_num_threads(max(2, n_cpu - num_dl_workers + 2))
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=num_dl_workers, drop_last=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=min(2, num_dl_workers), persistent_workers=True,
    )

    model = Ball3DLifterNet(in_dim=FEATURE_DIM, hidden_dim=args.hidden_dim, num_heads=4, dropout=0.08, max_len=SEQ_LEN).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] Ball3DLifterNet params={n_params:,} (hidden={args.hidden_dim}, T={SEQ_LEN}, F={FEATURE_DIM})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    best_score = 999.0
    history = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        acc = {"loss": 0.0, "ray": 0.0, "dir": 0.0, "vel": 0.0, "state": 0.0}
        steps = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, stats = compute_loss(model, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            for k in acc:
                acc[k] += stats[k]
            steps += 1
        sched.step()

        val_m = evaluate(model, val_loader, device)
        score = 0.30 * val_m["held_3d_m"] + 0.35 * val_m["pass_3d_m"] + 0.35 * val_m["shot_3d_m"]
        is_best = score < best_score
        if is_best:
            best_score = score
            torch.save({"model": model.state_dict(), "args": vars(args), "val": val_m}, out_dir / "best.pt")

        row = {
            "epoch": ep,
            "lr": float(sched.get_last_lr()[0]),
            "train_loss": acc["loss"] / max(1, steps),
            **val_m,
            "score": score,
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(row)
        print(
            f"[ep {ep:02d}/{args.epochs}] loss={row['train_loss']:.4f} | "
            f"3D={val_m['mae_3d_m']:.3f}m (med={val_m['med_3d_m']:.3f}m, Z={val_m['mae_z_m']:.3f}m) | "
            f"held={val_m['held_3d_m']:.2f}m pass={val_m['pass_3d_m']:.2f}m shot={val_m['shot_3d_m']:.2f}m (shotZ={val_m['shot_z_m']:.2f}m) "
            f"occ={val_m['occ_3d_m']:.2f}m st={val_m['state_acc']*100:.1f}% "
            f"({row['sec']}s){' *BEST*' if is_best else ''}",
            flush=True,
        )

    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    export_onnx(model, out_dir / "ball3d_lifter.onnx")
    (out_dir / "metrics.json").write_text(json.dumps({"best_val": ckpt["val"], "history": history, "total_sec": round(time.time() - t_start, 1)}, indent=2))
    print(f"[done] Total elapsed {time.time() - t_start:.1f}s | best weighted 3D={best_score:.3f}m", flush=True)


if __name__ == "__main__":
    main()
