"""Deterministic basketball physics: flight with drag + spin, collisions with floor, rim (torus),
backboard (box), net damping, arena walls, and a physics-backed shot solver.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.court import CourtSpec
from ..core.geom import G
from ..core.skeleton import J

RHO_AIR = 1.2
CD = 0.47
MISS_TYPES = ["front_rim", "back_rim", "left_rim", "right_rim", "airball", "backboard_miss", "in_and_out"]
_MISS_POOL = ["front_rim", "back_rim", "left_rim", "right_rim", "back_rim",
              "front_rim", "in_and_out", "airball", "backboard_miss"]


@dataclass
class Contact:
    t: float
    kind: str                 # floor | rim | backboard | wall | net | made
    pos: np.ndarray
    side: int = 0
    speed: float = 0.0


@dataclass
class ShotArc:
    """Flight through the first descending rim-plane crossing, at physics substep resolution."""
    apex_m: float
    entry_angle_deg: float | None = None


@dataclass
class BallState:
    pos: np.ndarray
    vel: np.ndarray
    spin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def copy(self):
        return BallState(self.pos.copy(), self.vel.copy(), self.spin.copy())


class BallPhysics:
    """Free-flight ball integrator with collisions. Call step(state, dt) repeatedly."""

    def __init__(self, court: CourtSpec, substep: float = 1 / 720, arena_margin: float = 4.0):
        self.c, self.r, self.m = court, court.ball_radius, court.ball_mass
        self.I = 2.0 / 3.0 * self.m * self.r ** 2       # hollow sphere
        self.k_drag = 0.5 * RHO_AIR * CD * math.pi * self.r ** 2 / self.m
        self.h = substep
        self.e_floor, self.mu_floor = 0.78, 0.55
        self.e_rim, self.mu_rim = 0.55, 0.25
        self.e_board, self.mu_board = 0.62, 0.3
        self.wall_x = court.half_length + arena_margin
        self.wall_y = court.half_width + arena_margin
        self.board_outline = court.fan_profile() if court.board_shape == "fan" else None
        if self.board_outline is not None:
            self.board_edges = np.roll(self.board_outline, -1, axis=0) - self.board_outline
            self.board_edge_lengths_sq = (self.board_edges ** 2).sum(axis=1)
        self.net_depth = 0.42
        self.rolling_decel = 0.35

    def player_contact(self, st, start, dt, players, previous_poses=None):
        """Sweep the free ball against moving heads and torsos after a score or stoppage."""
        hit = None

        def sweep(center, motion, radius, cylinder=False):
            nonlocal hit
            d, v = start - center, st.pos - start - motion
            if cylinder:
                d[2] = v[2] = 0.
            a, b, c = v @ v, d @ v, d @ d - radius ** 2
            disc = b*b - a*c
            if b >= 0 or disc < 0 or a < 1e-14:
                return
            u = max(0., (-b - math.sqrt(disc)) / a)
            if u > 1 or (hit is not None and u >= hit[0]):
                return
            if cylinder and start[2] + u * (st.pos[2] - start[2]) > center[2] + u * motion[2]:
                return
            normal = d + u * v
            normal /= max(np.linalg.norm(normal), 1e-9)
            closing = (motion / dt - st.vel) @ normal
            if closing > 0:
                hit = u, normal * (1.25 * closing)

        for p in players:
            height = p.body.height
            pose = getattr(p, "joints", None)
            top, rise = 0.84 * height, 0.
            if pose is not None:
                # A dunker's head can be well above and ahead of the standing capsule.
                old = previous_poses.get(p.pid) if previous_poses is not None else None
                if old is None:
                    old = pose
                sweep(old[J["head"]], pose[J["head"]] - old[J["head"]], self.r + 0.068 * height)
                top = old[J["chest"], 2]
                rise = pose[J["chest"], 2] - top
            center = np.r_[p.pos - dt * p.vel, top]
            motion = np.r_[dt * p.vel, rise]
            radius = self.r + 0.14 * height
            sweep(center, motion, radius, cylinder=True)
            sweep(center, motion, radius)

        if hit is not None:
            # Only advance the reflected velocity for the remainder of this step.
            u, impulse = hit
            st.vel += impulse
            st.pos += impulse * ((1 - u) * dt)

    def _impulse(self, st: BallState, n, e, mu):
        """Apply collision impulse with friction-spin coupling (n points surface -> ball)."""
        vn = np.dot(st.vel, n)
        if vn >= 0:
            return 0.0
        r_vec = -n * self.r
        v_contact = st.vel + np.cross(st.spin, r_vec)
        vt = v_contact - np.dot(v_contact, n) * n
        jn = -(1 + e) * vn * self.m
        st.vel = st.vel + jn / self.m * n
        vt_n = np.linalg.norm(vt)
        if vt_n > 1e-9:
            k = 1.0 / self.m + self.r ** 2 / self.I
            J = -min(mu * jn, vt_n / k) * (vt / vt_n)
            st.vel = st.vel + J / self.m
            st.spin = st.spin + np.cross(r_vec, J) / self.I
        return -vn

    def _rim_collide(self, st: BallState, side: int, contacts, t):
        c = self.c
        C = c.rim_center(side)
        dh = np.array([st.pos[0] - C[0], st.pos[1] - C[1], 0.0])
        dhn = np.linalg.norm(dh)
        if dhn < 1e-9:
            return
        q = C + dh / dhn * (c.rim_radius + c.rim_tube)
        v = st.pos - q
        dist = np.linalg.norm(v)
        if dist < self.r + c.rim_tube:
            n = v / max(dist, 1e-9)
            st.pos = q + n * (self.r + c.rim_tube + 1e-5)
            sp = self._impulse(st, n, self.e_rim, self.mu_rim)
            if sp > 0.05:
                contacts.append(Contact(t, "rim", st.pos.copy(), side, sp))

    def _board_collide(self, st: BallState, side: int, contacts, t):
        c = self.c
        fx = c.backboard_x(side)
        x0, x1 = sorted([fx, fx + side * c.backboard_thickness])
        hw = c.backboard_width / 2
        q = np.minimum(np.maximum(st.pos, np.array([x0, -hw, c.backboard_bottom])),
                       np.array([x1, hw, c.backboard_bottom + c.backboard_height]))
        if self.board_outline is not None and abs(st.pos[0] - q[0]) < self.r:
            delta, edge = st.pos[1:] - self.board_outline, self.board_edges
            if np.any(edge[:, 0] * delta[:, 1] - edge[:, 1] * delta[:, 0] < 0):
                f = np.clip((edge * delta).sum(axis=1) / self.board_edge_lengths_sq, 0, 1)
                cands = self.board_outline + f[:, None] * edge
                q[1:] = cands[np.argmin(((st.pos[1:] - cands) ** 2).sum(axis=1))]
        v = st.pos - q
        dist = np.linalg.norm(v)
        if dist < self.r:
            n = np.array([-side, 0.0, 0.0]) if dist < 1e-9 else v / dist
            st.pos = q + n * (self.r + 1e-5)
            sp = self._impulse(st, n, self.e_board, self.mu_board)
            if sp > 0.05:
                contacts.append(Contact(t, "backboard", st.pos.copy(), side, sp))
        # Rim support bracket between rim and board
        rim_x = c.basket_x(side) + side * (c.rim_radius + c.rim_tube)
        q = np.minimum(np.maximum(st.pos, np.array([min(fx, rim_x), -0.06, c.rim_height - 0.08])),
                       np.array([max(fx, rim_x), 0.06, c.rim_height]))
        v = st.pos - q
        dist = np.linalg.norm(v)
        if 1e-9 < dist < self.r:
            n = v / dist
            st.pos = q + n * (self.r + 1e-5)
            self._impulse(st, n, self.e_rim, self.mu_rim)

    def step(self, st: BallState, dt: float, t0: float = 0.0, arc: ShotArc | None = None):
        """Advance the state by dt (in substeps). Returns list of Contact events."""
        contacts: list[Contact] = []
        n = max(1, int(math.ceil(dt / self.h)))
        h = dt / n
        c, r, k_drag = self.c, self.r, self.k_drag
        rim_r, rim_h = c.rim_radius, c.rim_height
        magnus_k = 0.5 * RHO_AIR * math.pi * (r ** 3) / self.m * 0.5
        spin_decay, net_xy, net_z = 1.0 - 0.02 * h, 1.0 - 6.0 * h, 1.0 - 3.0 * h
        wall_x, wall_y = self.wall_x - r, self.wall_y - r
        rim_pts = tuple((s, *(float(v) for v in c.rim_center(s))) for s in (-1, 1))
        px, py, pz = float(st.pos[0]), float(st.pos[1]), float(st.pos[2])
        vx, vy, vz = float(st.vel[0]), float(st.vel[1]), float(st.vel[2])
        sx, sy, sz = float(st.spin[0]), float(st.spin[1]), float(st.spin[2])

        def _sync_in():
            st.pos[0], st.pos[1], st.pos[2] = px, py, pz
            st.vel[0], st.vel[1], st.vel[2] = vx, vy, vz
            st.spin[0], st.spin[1], st.spin[2] = sx, sy, sz

        def _sync_out():
            return (float(st.pos[0]), float(st.pos[1]), float(st.pos[2]),
                    float(st.vel[0]), float(st.vel[1]), float(st.vel[2]),
                    float(st.spin[0]), float(st.spin[1]), float(st.spin[2]))

        for i in range(n):
            t = t0 + (i + 1) * h
            ppx, ppy, ppz = px, py, pz
            speed = math.sqrt(vx * vx + vy * vy + vz * vz)
            kd = k_drag * speed
            ax, ay, az = -kd * vx, -kd * vy, -G - kd * vz
            if speed > 1.0:
                ax += magnus_k * (sy * vz - sz * vy)
                ay += magnus_k * (sz * vx - sx * vz)
                az += magnus_k * (sx * vy - sy * vx)
            vx += ax * h
            vy += ay * h
            vz += az * h
            px += vx * h
            py += vy * h
            pz += vz * h
            if arc is not None and arc.entry_angle_deg is None:
                if pz > arc.apex_m:
                    arc.apex_m = pz
                if ppz >= rim_h > pz:
                    arc.entry_angle_deg = math.degrees(math.atan2(-vz, math.hypot(vx, vy)))
            sx *= spin_decay
            sy *= spin_decay
            sz *= spin_decay
            for side, cx, cy, cz in rim_pts:
                dx, dy, dz = px - cx, py - cy, pz - cz
                if -self.net_depth < dz < 0.0 and (dx * dx + dy * dy) < rim_r * rim_r:
                    vx *= net_xy
                    vy *= net_xy
                    if vz < -1.0:
                        vz *= net_z
                if abs(dx) < 1.6 and abs(py) < 1.3 and abs(dz) < 1.5:
                    _sync_in()
                    self._rim_collide(st, side, contacts, t)
                    self._board_collide(st, side, contacts, t)
                    px, py, pz, vx, vy, vz, sx, sy, sz = _sync_out()
                    if ppz >= cz > pz and vz < 0.0:
                        u = (ppz - cz) / (ppz - pz)
                        crx, cry = ppx + u * (px - ppx), ppy + u * (py - ppy)
                        if math.hypot(crx - cx, cry - cy) <= rim_r - r:
                            contacts.append(Contact(t, "made", np.array([crx, cry, cz]), side, -vz))
            if pz < r:
                pz = r
                if vz < -0.25:
                    _sync_in()
                    sp = self._impulse(st, np.array([0.0, 0.0, 1.0]), self.e_floor, self.mu_floor)
                    px, py, pz, vx, vy, vz, sx, sy, sz = _sync_out()
                    contacts.append(Contact(t, "floor", np.array([px, py, pz]), 0, sp))
                else:
                    vz = 0.0
                    sp = math.hypot(vx, vy)
                    if sp > 1e-6:
                        s_fac = 1.0 - min(sp, self.rolling_decel * h) / sp
                        vx *= s_fac
                        vy *= s_fac
                    sx, sy, sz = -vy / r, vx / r, 0.0
            for axis, lim in ((0, wall_x), (1, wall_y)):
                coord = px if axis == 0 else py
                if abs(coord) > lim:
                    sgn = 1.0 if coord > 0.0 else -1.0
                    if axis == 0:
                        px, normal = sgn * lim, np.array([-sgn, 0.0, 0.0])
                    else:
                        py, normal = sgn * lim, np.array([0.0, -sgn, 0.0])
                    _sync_in()
                    sp = self._impulse(st, normal, 0.4, 0.4)
                    px, py, pz, vx, vy, vz, sx, sy, sz = _sync_out()
                    if sp > 0.3:
                        contacts.append(Contact(t, "wall", np.array([px, py, pz]), 0, sp))
        _sync_in()
        return contacts

    def simulate(self, st: BallState, duration: float, frame_dt: float, stop=None, arc=None):
        """Simulate a copy of `st`; returns (positions[T,3], velocities, contacts, final_state)."""
        s = st.copy()
        P, V, allc, t = [s.pos.copy()], [s.vel.copy()], [], 0.0
        for _ in range(int(math.ceil(duration / frame_dt))):
            cs = self.step(s, frame_dt, t, arc=arc)
            t += frame_dt
            allc.extend(cs)
            P.append(s.pos.copy())
            V.append(s.vel.copy())
            if stop is not None and stop(s, cs, t):
                break
        return np.array(P), np.array(V), allc, s


def launch_velocity(p0, target, angle_deg, k_drag=0.0, iters=30):
    """Velocity to pass through `target` launched from p0 at elevation angle (deg), with drag."""
    p0, target = np.asarray(p0, float), np.asarray(target, float)
    d = target - p0
    dh = math.hypot(d[0], d[1])
    dirh = np.array([d[0], d[1], 0.0]) / max(dh, 1e-9)
    th = math.radians(angle_deg)
    cth, sth = math.cos(th), math.sin(th)
    denom = 2 * cth ** 2 * (dh * math.tan(th) - d[2])
    if denom <= 0:
        return None
    v0 = math.sqrt(G * dh * dh / denom)
    if k_drag <= 0:
        return dirh * v0 * cth + np.array([0, 0, v0 * sth])
    p0z, tgt_z = float(p0[2]), float(target[2])

    def height_at(v):
        vh, vz, pz, h, trav = v * cth, v * sth, p0z, 1.0 / 600.0, 0.0
        for _ in range(6000):
            kd = k_drag * math.hypot(vh, vz)
            vh -= kd * vh * h
            vz -= (G + kd * vz) * h
            pz += vz * h
            trav += abs(vh) * h
            if trav >= dh:
                return pz - tgt_z
            if pz < -1.0:
                return -10.0
        return -10.0

    lo, hi = v0 * 0.9, v0 * 1.3
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if height_at(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-4:
            break
    v = 0.5 * (lo + hi)
    return dirh * (v * cth) + np.array([0.0, 0.0, v * sth])


def plan_shot(phys: BallPhysics, p0, side: int, want_make: bool, rng: np.random.Generator,
              shot_kind: str = "jumper", miss_type: str | None = None, bank: bool = False,
              frame_dt: float = 1 / 60, max_tries: int = 60):
    """Find a release velocity + spin that realises the desired outcome under the physics."""
    c, C = phys.c, phys.c.rim_center(side)
    p0 = np.asarray(p0, float)
    dvec = C - p0
    dh = math.hypot(dvec[0], dvec[1])
    fwd = np.array([dvec[0], dvec[1], 0.0]) / max(dh, 1e-9)
    lat = np.array([-fwd[1], fwd[0], 0.0])
    best = None
    close_finish = (dh < 1.2 and shot_kind in ("layup", "tip", "dunk_tip")) or (dh < 2.8 and shot_kind == "finger_roll")
    board_x = c.backboard_x(side) - side * phys.r
    glass_available = (board_x - p0[0]) * side > phys.r
    for k in range(max_tries):
        bank_attempt = k >= 2 * max_tries // 3 if shot_kind == "finger_roll" else k < max(1, max_tries // 3)
        try_bank = bank or (close_finish and glass_available and bank_attempt)
        if close_finish:
            ang = rng.uniform(52, 68)
        elif bank and want_make:
            ang = rng.uniform(46, 60)
        elif shot_kind == "floater":
            ang = rng.uniform(72, 82) if (want_make and dh < 1.0 and p0[2] < C[2]) else rng.uniform(60, 72)
        elif shot_kind in ("layup", "dunk_tip", "tip"):
            ang = rng.uniform(55, 68)
        elif shot_kind == "free_throw":
            ang = rng.uniform(49, 55)
        else:
            ang = rng.uniform(44, 54) + (3 if dh < 4 else 0)
        aim = C.copy()
        if want_make:
            if try_bank:
                aim = np.array([board_x + side * abs(board_x - C[0]) / phys.e_board, rng.normal(0, 0.05),
                                C[2] + rng.uniform(-0.04, 0.12)])
            elif not close_finish and shot_kind == "layup" and rng.random() < 0.6:
                aim = np.array([c.backboard_x(side) - side * (phys.r + 0.005),
                                rng.normal(0, 0.08) + (0.12 * np.sign(p0[1]) if abs(p0[1]) > 0.5 else 0.0),
                                c.rim_height + rng.uniform(0.25, 0.42)])
            else:
                aim = C + fwd * rng.normal(0.0, 0.05) + lat * rng.normal(0, 0.035)
        else:
            mt = miss_type or rng.choice(_MISS_POOL, p=None)
            if mt == "front_rim":
                aim = C - fwd * rng.uniform(0.17, 0.30) + lat * rng.normal(0, 0.05)
            elif mt == "back_rim":
                aim = C + fwd * rng.uniform(0.16, 0.30) + lat * rng.normal(0, 0.05)
            elif mt in ("left_rim", "right_rim"):
                aim = C + lat * (1 if mt == "left_rim" else -1) * rng.uniform(0.17, 0.28) + fwd * rng.normal(0, 0.06)
            elif mt == "in_and_out":
                outer = 0.18 if k < max_tries / 2 else c.rim_radius + c.rim_tube
                aim = C + lat * rng.choice([-1, 1]) * rng.uniform(0.12, outer) + fwd * rng.uniform(0.05, 0.15)
            elif mt == "airball":
                aim = C + fwd * rng.choice([-1, 1]) * rng.uniform(0.6, 1.1) + lat * rng.normal(0, 0.4)
            elif mt == "backboard_miss":
                aim = np.array([c.backboard_x(side) - side * (phys.r + 0.005),
                                rng.uniform(0.35, 0.6) * rng.choice([-1, 1]), c.rim_height + rng.uniform(0.35, 0.6)])
            miss_type_used = mt
        if close_finish and want_make and not try_bank:
            apex = max(C[2], p0[2]) + rng.uniform(0.18, 0.48)
            rise = apex - p0[2]
            ang = math.degrees(math.atan2(2 * (rise + math.sqrt(rise * (apex - aim[2]))), np.linalg.norm(aim[:2] - p0[:2])))
        vel = launch_velocity(p0, aim, ang, phys.k_drag)
        if vel is None:
            continue
        spin_rate = rng.uniform(1.5, 3.0) if shot_kind not in ("layup", "finger_roll") else rng.uniform(0.5, 2)
        spin = -lat * (spin_rate * 2 * math.pi)
        made = {"v": False}

        def stop(s, cs, t):
            if any(cc.kind == "made" for cc in cs):
                made["v"] = True
            return ((made["v"] and s.pos[2] < c.rim_height - 0.6)
                    or (t > 0.6 and s.pos[2] < 1.6 and not made["v"]) or t > 4.0)

        arc = ShotArc(float(p0[2]))
        traj, _, contacts, _ = phys.simulate(BallState(p0.copy(), vel, spin), 4.5, frame_dt, stop, arc=arc)
        outcome = made["v"]
        res = dict(vel=vel, spin=spin, traj=traj, arc=arc, contacts=contacts, made=outcome, aim=aim, angle=ang,
                   miss_type=None if want_make else miss_type_used)
        if outcome != want_make:
            continue
        if close_finish and traj[:, 2].max() > c.rim_height + 0.90:
            continue
        if want_make and (close_finish or try_bank):
            first_make = next(i for i, cc in enumerate(contacts) if cc.kind == "made")
            if close_finish and contacts[first_make].t > 0.95:
                continue
            if try_bank:
                glass = next((cc for cc in contacts[:first_make] if cc.kind == "backboard" and cc.side == side), None)
                if glass is None:
                    continue
                if close_finish and (abs(glass.pos[1]) > 0.295 or not C[2] <= glass.pos[2] <= C[2] + 0.45):
                    best = best or res
                    continue
        if not want_make and miss_type_used == "in_and_out" and not any(cc.kind == "rim" for cc in contacts):
            best = best or res
            continue
        return res
    return best
