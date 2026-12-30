"""Venue surroundings: arena bowls, instanced 3D crowd, jumbotron, gym bleachers, and outdoor fencing."""
from __future__ import annotations

import math

import numpy as np

from sim2rim.render.bl_dsl import (
    add_box,
    box,
    boxes_mesh,
    material,
    mesh_object,
    no_emit_sampling,
    quad,
    set_ray_visibility,
    tag_far_bg,
)
from sim2rim.render.context import bench_colors
from sim2rim.render.seating import ARENA_ROW_DEPTH, Sightlines, Tier, lower_bowl_profile, occupancy
from sim2rim.render.spectators import CrowdController, crowd_material, load_protos, spawn

_Z = np.array([0.0, 0.0, 1.0])


def outdoor_fence_sides(cp: np.ndarray, W: float, *, margin: float = 3.5) -> list[str]:
    """Perimeter sides that get an outdoor chain-link fence without obstructing any camera."""
    pts = np.asarray(cp, float).reshape(-1, 3) if cp is not None and len(cp) else np.zeros((0, 3))
    cam_far = bool(len(pts) and np.any(pts[:, 1] > W + margin))
    cam_near = bool(len(pts) and np.any(pts[:, 1] < -(W + margin)))
    sides = ["left", "right"]
    if not cam_far:
        sides.insert(0, "far")
    elif not cam_near:
        sides.insert(0, "near")
    return sides


def _row_boxes(name, xs, ys, zs, size, mat, col, *, far: bool = True):
    xs, ys, zs = np.broadcast_arrays(np.asarray(xs, float), np.asarray(ys, float), np.asarray(zs, float))
    ob = boxes_mesh(name, np.stack([xs, ys, zs], -1), np.tile(size, (len(xs), 1)), mat, col)
    return tag_far_bg(ob) if far else ob


def build_hall_shell(col, Lw: float, Ww: float, Hw: float, m_wall, m_ceil, *, wall_thick: float = 0.5) -> None:
    for nm, size, cen in (("wall_far", (2 * Lw, wall_thick, Hw), (0, Ww, Hw / 2)),
                          ("wall_near", (2 * Lw, wall_thick, Hw), (0, -Ww, Hw / 2)),
                          ("wall_left", (wall_thick, 2 * Ww, Hw), (-Lw, 0, Hw / 2)),
                          ("wall_right", (wall_thick, 2 * Ww, Hw), (Lw, 0, Hw / 2))):
        tag_far_bg(add_box(nm, size, cen, m_wall, col))
    tag_far_bg(add_box("ceiling", (2 * Lw, 2 * Ww, 0.3), (0, 0, Hw), m_ceil, col))


def _chairs(name, pos, yaw, fabric, frame, col, *, tier=False):
    """Padded seats and raked backs on pedestals or courtside folding frames."""
    if not len(pos):
        return
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.cross(_Z, forward)

    def parts(suffix, spec, mat):
        centers = np.concatenate([pos + x * forward + y * left + z * _Z for x, y, z, *_ in spec])
        sizes = np.repeat([size for *_, size in spec], len(pos), axis=0)
        obj = boxes_mesh(f"{name}{suffix}", centers, sizes, mat, col, yaw=yaw)
        if tier:
            tag_far_bg(obj)
            set_ray_visibility(obj, shadow=False, diffuse=False, motion_blur=False, camera_cull=True)

    parts("", [(0, 0, 0.41, (0.43, 0.48, 0.07)),
               (-0.226, 0, 0.62, (0.055, 0.49, 0.37)),
               (-0.244, 0, 0.84, (0.06, 0.45, 0.08))], fabric)
    if tier:
        parts("_pedestal", [(-0.07, 0, 0.19, (0.16, 0.21, 0.38))], frame)
    else:
        legs = [(x, y, 0.19, (0.027, 0.027, 0.38)) for x in (-0.17, 0.17) for y in (-0.20, 0.20)]
        parts("_frame", legs + [(-0.215, y, 0.57, (0.026, 0.024, 0.39)) for y in (-0.22, 0.22)], frame)


def _entry_steps(st, col, mat, z_base, run):
    """Connect the two outer aisles to floor or concourse through breaks in the fascia."""
    front = st.d0 - st.apron
    outer = max(s for s in st.aisles if s + 0.60 < st.half - run)
    clear = st.sight.clear([-outer, outer], front - run, st.z0, margin=0.75)
    gates = [(s - 0.59, s + 0.59) for s, ok in zip((-outer, outer), clear) if ok]
    count = max(1, math.ceil((st.z0 - z_base) / 0.20) - 1)
    centers, sizes = [], []
    for a, b in gates:
        for i in range(count):
            h = (i + 1) * (st.z0 - z_base) / (count + 1)
            centers.append(st.sight.P((a + b) / 2, front - run + (i + 0.5) * run / count, z_base + h / 2))
            sizes.append([b - a, run / count, h])
    if centers:
        tag_far_bg(boxes_mesh(f"entry_steps_{st.nm}", centers, sizes, mat, col, yaw=st.yaw + math.pi / 2))
    return gates


def build_tier(st, col, m_step, m_trim, m_seat=None, m_front=None):
    """Build the treads, two-step aisle stairs, safety strips and seat hardware."""
    P = st.sight.P
    steps, trim = [], []
    yaw = st.yaw + math.pi / 2
    for i in range(st.rows):
        front = st.d0 + i * st.depth
        z = st.z0 + i * st.riser
        extra = st.apron if i == 0 else 0
        for a, b in st.sight.spans(st.half_span(i), front - extra, z):
            center = P((a + b) / 2, front + (st.depth - extra) / 2, z / 2)
            steps.append((center, [b - a, st.depth + extra, z]))
            for s in st.aisles:
                if s - 0.55 < a or s + 0.55 > b or i == st.rows - 1:
                    continue
                d = front + st.depth * 0.5
                if st.sight.clear([s], d, z + st.riser / 2, margin=0.58)[0]:
                    steps.append((P(s, d + st.depth / 4, z + st.riser / 4), [1.10, st.depth / 2, st.riser / 2]))
                    trim.append((P(s, d + 0.03, z + st.riser / 2 + 0.002), [1.10, 0.06, 0.004]))
                    trim.append((P(s, front + 0.03, z + 0.002), [1.10, 0.06, 0.004]))
    for tag, parts, mat in (("tier", steps, m_step), ("stair_edges", trim, m_trim)):
        if parts:
            centers, sizes = zip(*parts)
            tag_far_bg(boxes_mesh(f"{tag}_{st.nm}", centers, sizes, mat, col, yaw=yaw))
    if m_front is not None:
        front = st.d0 - st.apron - 0.01
        gates = _entry_steps(st, col, m_step, 0.0, 0.58) if st.seats else []
        for a, b in st.sight.spans(st.half_span(0), front, st.z0 + 0.14, gates=gates):
            tag_far_bg(add_box(f"front_{st.nm}", np.abs(st.sight.u) * (b - a) + np.abs(st.sight.v) * 0.02 + _Z * (st.z0 + 0.14),
                               P((a + b) / 2, front, (st.z0 + 0.14) / 2), m_front, col))
    if st.seats:
        pos, _, _, _ = st.positions(head=0.90)
        _chairs(f"seats_{st.nm}", pos, st.yaw, m_seat, m_step, col, tier=True)


def _scorers_table(col, width, depth, height, y, mat, *, x=0):
    add_box("scorers_table", (width, depth, 0.055), (x, y, height - 0.0275), mat, col)
    add_box("scorers_fascia", (width, 0.05, height - 0.055), (x, y - depth / 2 + 0.025, (height - 0.055) / 2), mat, col)


def _chairs_people(col, pos, yaw, m_chair, protos, rng, fill, tag, crowd: CrowdController | None = None,
                   *, stand_frac: float = 0.0, stand_mask: np.ndarray | None = None):
    _chairs(f"chairs_{tag}", pos, yaw, m_chair, m_chair, col)
    occ = rng.random(len(pos)) < fill
    if stand_frac <= 0.0 or stand_mask is None:
        return spawn(col, protos, pos[occ], np.full(int(occ.sum()), yaw), rng, stand_frac=stand_frac, tag=f"sp_{tag}", lively=True, crowd=crowd)
    ok_stand = occ & np.asarray(stand_mask, dtype=bool)
    only_sit = occ & ~ok_stand
    n = 0
    if only_sit.any():
        n += spawn(col, protos, pos[only_sit], np.full(int(only_sit.sum()), yaw), rng, stand_frac=0.0, tag=f"sp_{tag}", lively=True, crowd=crowd)
    if ok_stand.any():
        n += spawn(col, protos, pos[ok_stand], np.full(int(ok_stand.sum()), yaw), rng, stand_frac=stand_frac, tag=f"sp_{tag}s", lively=True, crowd=crowd)
    return n


def bench_staff(col, protos, rng, c, y_front, x_sides=(-1, 1), x0=5.0, x1=11.5, sgn=1, crowd=None, sight=None):
    n = 0
    for side in x_sides:
        k = min(int(rng.integers(1, 3)), max(1, int((x1 - x0) / 1.1)))
        xs = side * (x0 + (np.arange(k) + rng.uniform(0.25, 0.75, k)) * (x1 - x0) / k)
        if sight is not None:
            xs = xs[sight.clear(xs, y_front - c.half_width - 0.35, 2.0)]
            k = len(xs)
        pos = np.stack([xs, np.full(k, y_front) + sgn * rng.uniform(-0.04, 0.04, k), np.zeros(k)], -1)
        n += spawn(col, protos, pos, np.full(k, -sgn * math.pi / 2) + rng.normal(0, 0.25, k), rng,
                   kind="coach", tag=f"sp_staff{side}", lively=True, crowd=crowd)
    return n


def courtside(col, env, c, protos, rng, cp, team_cols, crowd: CrowdController):
    L, W, n = c.half_length, c.half_width, 0
    m_table = material("table", color=env.get("table_color", (0.03, 0.03, 0.05)), rough=0.4)
    m_chair = material("chairs", color=env.get("chair_color", (0.02, 0.02, 0.025)), rough=0.5)
    m_tfront = (no_emit_sampling(material("table_led", image=env["board_texture"], rough=0.5, emission=(1, 1, 1),
                                          emit_strength=env.get("board_emit", 1.2), uv_scale=(1, 1)))
                if env.get("board_texture") else m_table)
    for nm, sgn in (("far", 1), ("near", -1)):
        # Trim a local corridor for lenses sharing the apron. Floor seating
        # remains part of the real occlusion and ID passes in every view.
        sight = Sightlines(nm, L, W, cp[(cp[:, 2] < 4.0) & (cp[:, 1] * sgn < W + 4.2)])
        y_t, yaw_face = sgn * (W + 1.9), -sgn * math.pi / 2
        if nm == "far":
            xs = np.arange(-4.0, 4.01, 0.62)
            seated = np.zeros(len(xs), bool)
            for a, b in sight.spans(4.5, 1.52, 0.78):
                _scorers_table(col, b - a, 0.75, 0.78, y_t, m_table, x=(a + b) / 2)
                quad("table_front", [(a, y_t - 0.38, 0.02), (b, y_t - 0.38, 0.02),
                                     (b, y_t - 0.38, 0.76), (a, y_t - 0.38, 0.76)], m_tfront, col)
                seated |= (xs > a + 0.28) & (xs < b - 0.28)
            xs = xs[seated & sight.clear(xs, 2.12, 1.5)]
            n += _chairs_people(col, np.stack([xs, np.full(len(xs), y_t + sgn * 0.88), np.zeros(len(xs))], -1),
                                yaw_face, m_chair, protos, rng, 0.9, "table", crowd)
            crowd.team_mats = [crowd_material([rgb], team_share=0.90) for rgb in team_cols] if team_cols else None
            crowd.coach_mat = crowd_material(team_cols, dim=0.35, team_share=0.22) if team_cols else None
            for side in (-1, 1):
                xs = side * (5.6 + np.arange(13) * 0.6)
                for d, tag, fill in ((2.65, "bench", 0.58), (3.60, "bench2", 0.9)):
                    keep = sight.clear(xs, d - 0.66, 1.5)
                    n += _chairs_people(col, sight.P(xs[keep], d, 0), yaw_face, m_chair, protos, rng, fill, f"{tag}{side}", crowd)
            n += bench_staff(col, protos, rng, c, y_t - sgn * 0.30, sgn=sgn, crowd=crowd, sight=sight)
        else:
            xs = np.arange(-L + 0.9, L - 0.8, 0.60)
            # Match real NBA broadcast courtside distance (2.10..2.85m from near sideline)
            # and allow standing fans only where full camera sightlines clear 2.0m height.
            cs_rng = np.random.default_rng(int(rng.integers(1 << 30)))
            cs0_d = float(cs_rng.uniform(2.10, 2.85)) if cs_rng.random() < 0.60 else 2.90
            cam_elevated = bool(len(cp) and np.all(cp[:, 2] >= 5.5))
            cs_stand = 0.07 if cam_elevated else 0.0
            stand_sight = Sightlines(nm, L, W, cp) if cs_stand > 0.0 else None
            for r, d in enumerate((cs0_d, cs0_d + 0.95)):
                if not r and np.any((cp[:, 2] < 4.0) & (-cp[:, 1] >= W + 4.2)):
                    continue  # Single courtside row below a low tripod in the stands.
                keep = sight.clear(-xs, d - 0.66, 1.45)
                smask = stand_sight.clear(-xs[keep], d - 0.66, 2.0) if stand_sight is not None else None
                n += _chairs_people(col, sight.P(-xs[keep], d, 0), yaw_face, m_chair, protos, rng, 0.92, f"cs{r}", crowd,
                                    stand_frac=cs_stand, stand_mask=smask)
    for sgn in (1, -1):
        sight = Sightlines("right" if sgn > 0 else "left", L, W, cp)
        ys = np.concatenate([np.arange(-W + 0.8, -2.6, 0.6), np.arange(2.6, W - 0.7, 0.6)])
        seats = -sgn * ys
        keep = sight.clear(seats, 3.85 - 0.66, 1.45)
        n += _chairs_people(col, sight.P(seats[keep], 3.85, 0), math.pi if sgn > 0 else 0.0,
                            m_chair, protos, rng, 0.9, f"bl{sgn}", crowd)
    return n


def scoreboard(ctx, col, Hw: float) -> None:
    env = ctx.cfg["env"]
    z, w, h = min(Hw - 7.0, 17.0), 7.5, 4.2
    if not env.get("scoreboard_texture") or float(ctx.rig_positions[:, 2].max()) > z - h / 2 - 2.0:
        return
    m_scr = no_emit_sampling(material("jumbotron", image=env["scoreboard_texture"], rough=0.4, emission=(1, 1, 1),
                                      emit_strength=env.get("scoreboard_emit", 2.2), display_cfgs=ctx.display_cfgs()))
    m_body = material("jumbo_body", color=(0.015, 0.015, 0.018), rough=0.5, metal=0.4)
    tag_far_bg(add_box("jumbo_core", (w - 0.2, w - 0.2, h + 0.6), (0, 0, z), m_body, col))
    for k in range(4):
        a = k * math.pi / 2
        n, t = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        cen = n * (w / 2) + [0.0, 0.0, z]
        pts = [cen + st * t * (w * 0.48) + sz * _Z * (h / 2) - n * (0.25 if sz < 0 else 0.0)
               for st, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        tag_far_bg(quad(f"jumbo_screen_{k}", pts, m_scr, col))
    set_ray_visibility(tag_far_bg(boxes_mesh("jumbo_cables", [(sx * 2.5, sy * 2.5, (Hw + z + h / 2) / 2) for sx in (-1, 1) for sy in (-1, 1)],
                                             np.tile([0.06, 0.06, Hw - z - h / 2], (4, 1)), m_body, col)),
                       shadow=False, diffuse=False, motion_blur=False)


# --------------------------------------------------------------------------- venues
def build_arena(ctx, col) -> None:
    env, c, cfg, cp = ctx.cfg["env"], ctx.court, ctx.cfg, ctx.rig_positions
    L, W, rng = c.half_length, c.half_width, np.random.default_rng(cfg.get("seed", 0) * 7919 + 17)
    m_wall = material("wall", color=tuple(np.array(env.get("wall_color", (0.03, 0.03, 0.035))) * 0.6), rough=0.9)
    m_step = material("concrete", color=(0.035, 0.035, 0.04), rough=0.9)
    seat_cols = [(0.02, 0.03, 0.10), (0.10, 0.012, 0.012), (0.03, 0.03, 0.035), (0.012, 0.06, 0.03), (0.05, 0.05, 0.06)]
    m_seat = material("seats", color=seat_cols[int(rng.integers(len(seat_cols)))], rough=0.55)
    team_cols = bench_colors(cfg)
    protos = load_protos(ctx.root, crowd_material(team_cols, team_share=float(rng.choice([0.05, 0.12, 0.2, 0.35]))))
    fill = float(np.clip(env.get("crowd_fill", rng.uniform(0.55, 0.97)), 0, 1))

    d_side, d_base, gap = 4.2, 5.0, 1.6
    lo_rows, lo_depth = int(rng.integers(13, 18)), ARENA_ROW_DEPTH
    z0, front_apron, lo_rise = lower_bowl_profile(cp, W, lo_depth)
    up_rows, up_depth, up_rise = int(rng.integers(9, 14)), ARENA_ROW_DEPTH, 0.48
    lo_d = lo_rows * lo_depth + front_apron
    Lw = max(L + d_base + lo_d + gap + up_rows * up_depth + 1.0, float(np.abs(cp[:, 0]).max()) + 4.0)
    Ww = max(W + d_side + lo_d + gap + up_rows * up_depth + 1.0, float(np.abs(cp[:, 1]).max()) + 4.0)
    z_up0 = z0 + lo_rows * lo_rise + 1.5
    Hw = max(env.get("ceiling", 24), z_up0 + up_rows * up_rise + 6, float(cp[:, 2].max()) + 4)
    env["_Hw"] = float(Hw)

    skip = set(env.get("skip_stands", ()))
    m_trim = material("stair_nosing", color=(0.42, 0.38, 0.26), rough=0.77)
    build_hall_shell(col, Lw, Ww, Hw, m_wall, material("ceiling", color=env.get("ceiling_color", (0.012, 0.012, 0.014)), rough=0.95))
    m_truss = material("truss", color=(0.05, 0.05, 0.055), rough=0.6, metal=0.6)
    set_ray_visibility(_row_boxes("truss_x", np.linspace(-Lw + 4, Lw - 4, 9), 0.0, Hw - 1.2, (0.35, 2 * Ww, 0.9), m_truss, col),
                       shadow=False, diffuse=False, motion_blur=False)
    set_ray_visibility(_row_boxes("truss_y", 0.0, np.linspace(-Ww + 5, Ww - 5, 5), Hw - 2.0, (2 * Lw, 0.3, 0.5), m_truss, col),
                       shadow=False, diffuse=False, motion_blur=False)

    m_led = (no_emit_sampling(material("ribbon", image=env["board_texture"], rough=0.5, emission=(1, 1, 1),
                                       emit_strength=env.get("board_emit", 1.2) * 0.8)) if env.get("board_texture") else None)
    crowd = CrowdController(cuts=ctx.cuts, labels_only=ctx.stage in ("cpu", "labels", "id"))
    if env.get("crowd_motion", True) and ctx.n_frames > 1:
        crowd.setup_motion(ctx)

    n_crowd = 0
    for nm in ("far", "near", "left", "right"):
        if nm in skip:
            continue
        side = nm in ("far", "near")
        sight = Sightlines(nm, L, W, cp)
        half, d0 = (L + d_base, d_side) if side else (W + d_side, d_base)
        lo = Tier(nm, sight, half, d0, z0, lo_rows, lo_depth, lo_rise, apron=front_apron)
        build_tier(lo, col, m_step, m_trim, m_seat, m_wall)
        d1, z1 = lo.top()
        upper_half = half + lo_d + gap
        up = Tier(nm, sight, upper_half, d1 + gap, z_up0, up_rows, up_depth, up_rise, apron=0.28, aisle_every=7.2)
        build_tier(up, col, m_step, m_trim, m_seat)
        c_segs = list(sight.spans(upper_half if side else upper_half - gap, d1, z1))
        if c_segs:
            tag_far_bg(boxes_mesh(
                f"concourse_{nm}",
                [sight.P((a + b) / 2, d1 + gap / 2, z1 - 0.15) for a, b in c_segs],
                [[b - a, gap, 0.3] for a, b in c_segs], m_step, col, yaw=lo.yaw + math.pi / 2,
            ))
        fr = d1 + gap - 0.02
        gates = _entry_steps(up, col, m_step, z1, gap)
        for a, b in sight.spans(upper_half, fr, z_up0 + 0.35, gates=gates):
            u0, u1 = (a + upper_half) / 25, (b + upper_half) / 25
            tag_far_bg(quad(f"fascia_{nm}", [sight.P(a, fr, z1), sight.P(b, fr, z1),
                                              sight.P(b, fr, z_up0 + 0.35), sight.P(a, fr, z_up0 + 0.35)],
                            m_led or m_wall, col, uv=((u0, 0), (u1, 0), (u1, 1), (u0, 1))))
        for st, f_mul, tag in ((lo, 1.0, "lo"), (up, 0.85, "up")):
            pos, yaw, I, S = st.positions()
            occ = occupancy(S, I, min(fill * f_mul, 1), rng)
            near = occ & (I < 3) & (tag == "lo")
            # Keep spectators seated in front of cameras. Both tiers are shared by every view.
            stand_frac = 0.0 if np.any(sight.cameras[:, 1] >= st.d0 - 0.2) else 0.04
            for mask, suffix, lively in ((near, "n", True), (occ & ~near, "", False)):
                n_crowd += spawn(col, protos, pos[mask], yaw[mask], rng, tag=f"sp_{nm}_{tag}{suffix}", lively=lively,
                                 far=True, cast_shadow=False, glossy=(tag == "lo"), stand_frac=stand_frac, crowd=crowd)

    if m_led is not None:
        hb = 0.9
        m_board = no_emit_sampling(material("boards", image=env["board_texture"], rough=0.5, emission=(1, 1, 1),
                                            emit_strength=env.get("board_emit", 1.2), uv_scale=(3, 1)))
        for nm in ("far", "left", "right"):
            if nm in skip:
                continue
            sight = Sightlines(nm, L, W, cp)
            half = sight.extent
            d = (d_side if nm == "far" else d_base) - 0.12
            for a, b in sight.spans(half, d - 0.075, hb):
                size = abs(sight.u) * (b - a) + abs(sight.v) * 0.15 + _Z * hb
                v, f, _ = box(*size, sight.P((a + b) / 2, d, hb / 2))
                # Compute UVs in the uncut strip to keep the artwork aligned across gaps.
                uv = [((np.dot(co, sight.u) + half) / (2 * half), co[2] / hb) for co in v]
                tag_far_bg(mesh_object(f"board_{nm}", v, f, uv, m_board, col, smooth=False))

    # Keep benches and foreground occluders stable when bowl capacity changes.
    floor_rng = np.random.default_rng(cfg.get("seed", 0) * 7919 + 18)
    n_crowd += courtside(col, env, c, protos, floor_rng, cp, team_cols, crowd)
    scoreboard(ctx, col, Hw)
    ctx.log("arena: spectators", n_crowd, "fill", round(fill, 2), "skip", sorted(skip))


def build_gym(ctx, col) -> None:
    env, c, cfg, cp = ctx.cfg["env"], ctx.court, ctx.cfg, ctx.rig_positions
    L, W, rng, kind = c.half_length, c.half_width, np.random.default_rng(cfg.get("seed", 0) * 7919 + 23), env["type"]
    wall_c = np.array(env.get("wall_color", (0.5, 0.5, 0.48)))
    Lw = max(L + 3.0, L + env.get("wall_gap_x", 4), float(np.abs(cp[:, 0]).max()) + 3)
    Ww = max(W + 6.4, W + env.get("wall_gap_y", 5) + 3.0, float(np.abs(cp[:, 1]).max()) + 3)
    Hw = ctx.room_height()

    build_hall_shell(col, Lw, Ww, Hw, material("wall", color=tuple(wall_c), rough=0.85),
                     material("ceiling", color=env.get("ceiling_color", (0.55, 0.55, 0.52)), rough=0.9), wall_thick=0.4)
    accent = np.array(cfg["people"][0]["jersey_color"][:3]) if rng.random() < 0.5 else wall_c * 0.45
    hd = float(rng.uniform(1.6, 2.4))
    tag_far_bg(boxes_mesh("dado", [(0, Ww - 0.22, hd / 2), (0, -Ww + 0.22, hd / 2), (-Lw + 0.22, 0, hd / 2), (Lw - 0.22, 0, hd / 2)],
                          [(2 * Lw, 0.04, hd), (2 * Lw, 0.04, hd), (0.04, 2 * Ww, hd), (0.04, 2 * Ww, hd)],
                          material("wall_accent", color=tuple(np.clip(accent * 0.8 + 0.02, 0, 1)), rough=0.7), col))
    tag_far_bg(boxes_mesh("wall_pads", [(-Lw + 0.3, 0, 1.0), (Lw - 0.3, 0, 1.0)], [(0.12, 7.0, 1.9)] * 2,
                          material("wall_pad", color=tuple(np.clip(np.array(cfg["hoop"].get("pad_color", (0.05, 0.08, 0.3))), 0, 1)), rough=0.6), col))
    nx = int(2 * Lw / 3.2)
    _row_boxes("joists", np.linspace(-Lw + 1.5, Lw - 1.5, nx), 0.0, Hw - 0.55, (0.18, 2 * Ww, 0.8),
               material("joist", color=tuple(np.array(env.get("ceiling_color", (0.5, 0.5, 0.5))) * 0.55), rough=0.6, metal=0.3), col)
    dx = rng.uniform(-Lw + 3, Lw - 5, 3)
    tag_far_bg(boxes_mesh("doors", [(x, Ww - 0.19, 1.05) for x in dx] + [(-Lw + 0.19, rng.uniform(-Ww + 2, -W), 1.05)],
                          [(1.8, 0.05, 2.1)] * 3 + [(0.05, 1.8, 2.1)], material("door", color=(0.12, 0.08, 0.05), rough=0.5), col))
    _row_boxes("door_frames", dx, Ww - 0.2, 2.15, (2.0, 0.06, 0.1), material("door_frame", color=(0.25, 0.25, 0.26), rough=0.4, metal=0.5), col)
    if Hw > 7.5 and rng.random() < 0.8:
        nwin, side = int(2 * Lw / 4.0), (1 if "far" not in env.get("skip_stands", []) else -1)
        _row_boxes("windows", np.linspace(-Lw + 2.5, Lw - 2.5, nwin), side * (Ww - 0.19), Hw - 2.0, (2.6, 0.04, 1.5),
                   material("windows", color=(0.8, 0.85, 0.9), rough=0.2, emission=(0.85, 0.92, 1.0), emit_strength=float(rng.uniform(1.5, 5.0))), col)
    if env.get("scoreboard_texture"):
        x = Lw - 0.25
        tag_far_bg(quad("wall_sb", [(x, 2.2, Hw * 0.55), (x, -2.2, Hw * 0.55), (x, -2.2, Hw * 0.55 + 2.2), (x, 2.2, Hw * 0.55 + 2.2)],
                        no_emit_sampling(material("wall_scoreboard", image=env["scoreboard_texture"], rough=0.4,
                                                  emission=(1, 1, 1), emit_strength=1.2, display_cfgs=ctx.display_cfgs())), col))
    if env.get("banner_texture"):
        m_ban, nb = material("banners", image=env["banner_texture"], rough=0.8), int(env.get("banner_count") or int(rng.integers(3, 8)))
        y, z0b = Ww - 0.22, min(Hw - 3.6, 5.5)
        for k, x in enumerate(np.linspace(-Lw * 0.7, Lw * 0.7, nb)):
            tag_far_bg(quad(f"banner_{k}", [(x - 0.6, y, z0b), (x + 0.6, y, z0b), (x + 0.6, y, z0b + 1.8), (x - 0.6, y, z0b + 1.8)],
                            m_ban, col, uv=((k / nb, 0), ((k + 1) / nb, 0), ((k + 1) / nb, 1), (k / nb, 1))))

    skip, team_cols = set(env.get("skip_stands", ())), bench_colors(cfg)
    protos = load_protos(ctx.root, crowd_material(team_cols))
    m_wood = material("bleacher", color=tuple(np.array((0.42, 0.27, 0.13)) * rng.uniform(0.6, 1.2)), rough=0.5)
    m_bfront = material("bleacher_front", color=(0.07, 0.07, 0.08), rough=0.6)
    fill = float(env.get("crowd_fill", rng.uniform(0.05, 0.75) if kind == "gym" else rng.uniform(0.0, 0.08)))
    crowd = CrowdController(cuts=ctx.cuts, labels_only=ctx.stage in ("cpu", "labels", "id"),
                            team_mats=[crowd_material([rgb], team_share=0.90) for rgb in team_cols] if team_cols else None,
                            coach_mat=crowd_material(team_cols, dim=0.35, team_share=0.22) if team_cols else None)
    if env.get("crowd_motion", True) and ctx.n_frames > 1:
        crowd.setup_motion(ctx, budget=80)
    n_crowd = 0
    for nm in ("far", "near"):
        if nm in skip:
            continue
        d0 = float(rng.uniform(3.45, 3.75) if nm == "far" else rng.uniform(2.2, 3.2))
        st = Tier(nm, Sightlines(nm, L, W, cp), Lw - 3.0, d0, 0.22, int(np.clip((Ww - W - d0 - 0.4) / 0.78, 3, 9)),
                  0.78, 0.445, seats=False, aisle_every=9.0)
        build_tier(st, col, m_wood, m_bfront, m_front=m_bfront)
        pos, yaw, I, S = st.positions()
        occ = occupancy(S, I, fill, rng)
        n_crowd += spawn(col, protos, pos[occ], yaw[occ], rng, stand_frac=0.0, tag=f"sp_{nm}", lively=True, far=True, crowd=crowd)
    m_chair = material("chairs", color=env.get("chair_color", (0.3, 0.04, 0.04)), rough=0.6)
    if not np.any((cp[:, 1] > W) & (cp[:, 2] < 3.0)):
        for side in (-1, 1):
            xs = side * (3.5 + np.arange(9) * 0.6)
            n_crowd += _chairs_people(col, np.stack([xs, np.full(len(xs), W + 2.05), np.zeros(len(xs))], -1), -math.pi / 2,
                                      m_chair, protos, rng, 0.55 if kind == "gym" else 0.25, f"bench{side}", crowd)
        _scorers_table(col, 3.0, 0.7, 0.76, W + 2.05, material("table", color=(0.05, 0.05, 0.07), rough=0.5))
        n_crowd += bench_staff(col, protos, rng, c, W + 1.85, x0=8.6, x1=9.5, crowd=crowd)
        n_crowd += _chairs_people(col, np.stack([np.array([-0.9, 0.0, 0.9]), np.full(3, W + 2.93), np.zeros(3)], -1),
                                  -math.pi / 2, m_chair, protos, rng, 0.9, "table", crowd)
    ctx.log("gym: spectators", n_crowd, "fill", round(fill, 2))


def _outdoor_fence(col, L, W, cp, m_fence, m_curb):
    Lw, Ww = L + 4, W + 4
    # Trim every part of the spectator backdrop at the same physical gate.
    # In particular a baseline camera can sit just beyond the chain link.
    posts, rails, curbs = [], [], []
    for name in outdoor_fence_sides(cp, W):
        sight = Sightlines(name, L, W, cp)
        half = Lw if name in ("far", "near") else Ww
        verts, faces = [], []
        for a, b in sight.spans(half, 3.91, 3.71):
            length = b - a
            if length < 0.45:
                continue
            for slope in (-1, 1):
                for intercept in np.arange(a - 3.6, b + 3.6, 0.11):
                    z0, z1 = sorted(((a - intercept) / slope, (b - intercept) / slope))
                    bot, top = max(0.0, z0), min(3.6, z1)
                    if bot < top:
                        first = len(verts)
                        for z, off in ((bot, -0.002), (bot, 0.002), (top, 0.002), (top, -0.002)):
                            verts.append(sight.P(intercept + slope * z + off, 4.0, z))
                        faces.append(tuple(range(first, first + 4)))
            anchors = np.linspace(a, b, math.ceil(length / 3.0) + 1)
            posts.extend(sight.P(anchors, 4.0, 1.84))
            for z in (0.04, 1.82, 3.62):
                rails.append((sight.P((a + b) / 2, 4.0, z), abs(sight.u) * length + abs(sight.v) * 0.05 + _Z * 0.05))
            curbs.append((sight.P((a + b) / 2, 4.0, 0.03), abs(sight.u) * length + abs(sight.v) * 0.18 + _Z * 0.08))
        if verts:
            mesh_object(f"fence_{name}", verts, faces, None, m_fence, col, smooth=False)
    if posts:
        posts = np.unique(posts, axis=0)
        boxes_mesh("fence_posts", posts, np.tile([0.07, 0.07, 3.74], (len(posts), 1)), m_fence, col)
        boxes_mesh("fence_rails", *zip(*rails), m_fence, col)
        boxes_mesh("fence_curb", *zip(*curbs), m_curb, col)


def build_outdoor(ctx, col) -> None:
    c, cfg, cp = ctx.court, ctx.cfg, ctx.rig_positions
    L, W, rng = c.half_length, c.half_width, np.random.default_rng(cfg.get("seed", 0) * 7919 + 29)
    m_fence = material("fence", color=(0.35, 0.37, 0.38), rough=0.4, metal=0.7)
    Lw, Ww = L + 4, W + 4
    _outdoor_fence(col, L, W, cp, m_fence, material("curb", color=(0.24, 0.24, 0.25), rough=0.85))
    add_box("grass", (240, 240, 0.01), (0, 0, -0.009), material("grass", color=(0.12, 0.22, 0.06), rough=0.9), col)

    m_bench, protos = material("park_bench", color=(0.25, 0.16, 0.08), rough=0.6), load_protos(ctx.root, crowd_material([]))
    if not np.any((cp[:, 1] > W) & (cp[:, 2] < 3.0)):
        bx = np.array([-6.0, 0.0, 6.0])
        _row_boxes("benches", bx, W + 2.4, 0.42, (2.4, 0.45, 0.07), m_bench, col, far=False)
        boxes_mesh("bench_legs", [(x + s, W + 2.4, 0.2) for x in bx for s in (-1.0, 1.0)], np.tile([0.08, 0.4, 0.4], (6, 1)), m_bench, col)
        k = int(rng.integers(0, 8))
        xs = rng.choice(np.concatenate([b + np.array([-0.90, -0.30, 0.30, 0.90]) for b in bx]), k, replace=False)
        spawn(col, protos, np.stack([xs, np.full(k, W + 2.45), np.zeros(k)], -1), np.full(k, -math.pi / 2), rng, stand_frac=0.0, tag="sp_bench")
        k = int(rng.integers(0, 8))
        sx, sy, keep_st = rng.uniform(-Lw + 1.2, Lw - 1.2, k), rng.uniform(W + 3.1, Ww - 0.7, k), np.ones(k, bool)
        for ia in range(k):
            if any(keep_st[ib] and math.hypot(sx[ia] - sx[ib], sy[ia] - sy[ib]) < 0.85 for ib in range(ia)):
                keep_st[ia] = False
        spawn(col, protos, np.stack([sx[keep_st], sy[keep_st], np.zeros(int(keep_st.sum()))], -1),
              rng.uniform(-2.2, -0.9, int(keep_st.sum())), rng, kind="stand", tag="sp_stand")
