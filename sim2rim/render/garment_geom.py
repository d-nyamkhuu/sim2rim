"""Garment mesh topology, tailoring, shell geometry, and body region selection (no `bpy`)."""
from __future__ import annotations

from itertools import chain

import numpy as np
import trimesh
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra

from sim2rim.core.geom import unit as _unit


def _nrm(v):
    v = np.asarray(v, dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _poly_edges(polygons):
    if isinstance(polygons, np.ndarray) and polygons.ndim == 2:
        return polygons.astype(np.int64, copy=False).ravel(), np.roll(polygons, -1, axis=1).astype(np.int64, copy=False).ravel()
    c = np.fromiter((len(f) for f in polygons), np.int32, count=len(polygons))
    if not len(c):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    total = int(c.sum())
    lv = np.fromiter(chain.from_iterable(polygons), np.int64, count=total)
    starts = np.r_[0, np.cumsum(c[:-1], dtype=np.int64)]
    nxt = np.arange(total, dtype=np.int64) + 1
    nxt[starts + c - 1] = starts
    return lv, lv[nxt]


def _boundary_edges(polygons):
    a, b = _poly_edges(polygons)
    if not len(a):
        return np.zeros((0, 2), np.int64)
    e = np.sort(np.column_stack((a, b)), axis=1)
    return e[trimesh.grouping.group_rows(e, require_count=1)]


def _edge_graph(n, polygons, verts=None):
    a, b = _poly_edges(polygons)
    if not len(a):
        return csr_matrix((n, n), dtype=float), np.zeros((0, 2), np.int64)
    e = np.sort(np.column_stack((a, b)), axis=1)
    e = e[trimesh.grouping.unique_rows(e)[0]]
    w = np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1) if verts is not None else np.ones(len(e))
    return csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)), e


def _row_normalize(M):
    return diags(1.0 / np.maximum(np.asarray(M.sum(1)).ravel(), 1e-12)) @ M


def _round_shell_edges(verts, normals, polygons, edges=None):
    a, b = (_boundary_edges(polygons) if edges is None else edges).T
    src, dst = np.r_[a, b], np.r_[b, a]
    deg = np.bincount(src, minlength=len(verts))
    boundary = np.flatnonzero(deg == 2)
    if not len(boundary):
        return boundary
    keep = deg[src] == 2
    d_pair = dst[keep][np.argsort(src[keep], kind="mergesort")].reshape(-1, 2)
    n0, n1, original, normal = d_pair[:, 0], d_pair[:, 1], verts[boundary].copy(), normals[boundary]
    for _ in range(14):
        step = 0.5 * (verts[n0] + verts[n1]) - verts[boundary] + 0.045 * (original - verts[boundary])
        verts[boundary] += 0.6 * (step - np.sum(step * normal, axis=1)[:, None] * normal)
    return boundary


def _cuff_planes(verts, edges, bones):
    planes = {}
    for loop in trimesh.graph.connected_components(edges):
        mid = verts[loop].mean(0)
        head, tail = min(bones, key=lambda bn: np.linalg.norm(
            mid - (bn[0] + np.clip((mid - bn[0]) @ (bn[1] - bn[0]) / ((bn[1] - bn[0]) @ (bn[1] - bn[0])), 0, 1) * (bn[1] - bn[0]))))
        axis = _nrm(tail - head)
        center = head + axis * ((mid - head) @ axis)
        for i in loop:
            planes[int(i)] = center, axis
    return planes


def _sew_uniform(verts, normals, weights, faces, covered, scale, chest_z=None):
    panels = [faces[i] for i in covered]
    rim_edges = _boundary_edges(panels)
    seam = np.unique(rim_edges)
    G, _ = _edge_graph(len(verts), faces, verts)
    max_r = (0.18 if chest_z is not None else 0.10) * scale
    distance = dijkstra(G, directed=False, indices=seam, min_only=True, limit=max_r)
    radius = np.full(len(verts), 0.10 * scale)
    if chest_z is not None:
        radius[verts[:, 2] > chest_z] = 0.18 * scale
    ids = np.flatnonzero(distance < radius)
    A_sub = (G[ids] > 0).astype(float)
    W = _row_normalize(A_sub)
    blend = (0.6 * np.maximum(0, 1 - distance[ids] / (0.10 * scale)))[:, None]
    relaxed = verts.copy()
    _round_shell_edges(relaxed, normals, panels, rim_edges)
    disp = relaxed - verts
    G_seam = G[seam]
    shortest = np.array([G_seam.data[s:e].min() if e > s else np.inf for s, e in zip(G_seam.indptr[:-1], G_seam.indptr[1:])])
    disp[seam] *= np.minimum(1, 0.09 * shortest / np.maximum(np.linalg.norm(disp[seam], axis=1), 1e-9))[:, None]
    pinned, cols = np.isin(ids, seam), np.flatnonzero(weights[np.unique(A_sub.indices)].any(axis=0))
    field = np.column_stack((disp, weights[:, cols]))
    for _ in range(18):
        step = blend * (W @ field - field[ids])
        step[pinned, :3] = 0
        field[ids] += step
    if chest_z is not None:
        sh = (0.6 * (1 - distance[ids] / radius[ids]) * (verts[ids, 2] > chest_z))[:, None]
        wf = np.ascontiguousarray(field[:, 3:])
        for _ in range(96):
            wf[ids] += sh * (W @ wf - wf[ids])
        field[:, 3:] = wf
    verts[ids] += field[ids, :3]
    weights[np.ix_(ids, cols)] = field[ids, 3:]
    return np.clip(distance / (0.045 * scale), 0, 1)


def _triangulate(counts, fv):
    c, lv = np.asarray(counts, np.int32), np.asarray(fv, np.int32)
    if not len(c):
        return np.zeros((0, 3), np.int32)
    starts = np.r_[0, np.cumsum(c[:-1], dtype=np.int32)]
    tris, m3, m4 = [], c == 3, c == 4
    if np.any(m3):
        s3 = starts[m3]
        tris.append(np.column_stack((lv[s3], lv[s3 + 1], lv[s3 + 2])))
    if np.any(m4):
        s4 = starts[m4]
        tris.append(trimesh.geometry.triangulate_quads(np.column_stack((lv[s4], lv[s4 + 1], lv[s4 + 2], lv[s4 + 3]))))
    if np.any(mo := (~m3) & (~m4)):
        extra = [(lv[s0], lv[s0 + k], lv[s0 + k + 1]) for s0, cnt in zip(starts[mo], c[mo]) for k in range(1, int(cnt) - 1)]
        if extra:
            tris.append(np.asarray(extra, np.int32))
    return np.vstack(tris).astype(np.int32, copy=False) if tris else np.zeros((0, 3), np.int32)


def _vertex_normals(V, tris):
    return np.array(trimesh.Trimesh(vertices=V, faces=tris, process=False).vertex_normals, dtype=np.float64)


def _shoe_weights(coords, names, source):
    weights = np.zeros_like(source)
    for side, sign in (("l", 1), ("r", -1)):
        rows = coords[:, 0] * sign > 0
        cols = [names.index(b + "_" + side) for b in ("calf", "foot", "ball")]
        weights[np.ix_(rows, cols)] = source[np.ix_(rows, cols)]
        weights[rows & (weights.sum(1) == 0), cols[1]] = 1
    return weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)


def _fit_shell_edges(V, N, used, polys, off_v, surface, skin_weights, cuff_bones=(), uniform_ease=None):
    verts = V[used] + N[used] * (off_v if uniform_ease is None else off_v * uniform_ease[used])[:, None]
    weights, edges = skin_weights[used].copy(), _boundary_edges(polys)
    if uniform_ease is not None:
        edges = edges[np.all(uniform_ease[used[edges]] == 1, axis=1)]
        if not len(edges):
            return verts, weights
    boundary = _round_shell_edges(verts, N[used], polys, edges)
    cuffs = _cuff_planes(verts, edges, cuff_bones) if cuff_bones else {}
    if cuffs:
        boundary = sorted(cuffs)
    tree, triangles = surface
    for i in boundary:
        target = verts[i] - off_v[i] * N[used[i]]
        if i in cuffs:
            center, axis = cuffs[i]
            target -= axis * ((target - center) @ axis)
            point, _, tri, dist = tree.ray_cast(center, _nrm(target - center))
            if point is None or dist > 1.5 * np.linalg.norm(target - center):
                point, _, tri, _ = tree.find_nearest(target)
        else:
            point, _, tri, _ = tree.find_nearest(target)
        ids = triangles[tri]
        bary = np.clip(trimesh.triangles.points_to_barycentric(V[ids][None], np.asarray(point, float)[None])[0], 0, 1)
        bary /= max(float(bary.sum()), 1e-12)
        normal = _nrm(bary @ N[ids])
        if i in cuffs:
            across = normal - axis * (axis @ normal)
            fitted = np.asarray(point) + across * off_v[i] / max(across @ across, 0.25)
            verts[i] = fitted - axis * ((fitted - center) @ axis)
        else:
            verts[i] = np.asarray(point) + normal * off_v[i]
        weights[i] = bary @ skin_weights[ids]
    return verts, weights


def _bridge_hollows(verts, polys, direction, amount):
    G, _ = _edge_graph(len(verts), polys)
    W, amount = _row_normalize(G), amount.copy()
    amount[np.unique(_boundary_edges(polys))] = 0
    for _ in range(10):
        verts += (0.65 * amount * np.maximum(((W @ verts - verts) * direction).sum(1), 0))[:, None] * direction


def _jersey_offset(verts, hip_z, chest_z, scale, fit):
    """Loose body panel with a gathered lower edge. Coordinates are in rest metres."""
    x, y, z = verts.T / scale
    z = z - hip_z / scale
    angle = np.arctan2(y + 0.02, x)
    depth = np.clip(1 - z / ((chest_z - hip_z) / scale), 0, 1)
    # Inclined compression folds collect above the waistband. Keep the
    # number panel quieter and give each cut its own pleat pattern.
    phase = 4.5 * fit + 1.8 * np.sin(2 * angle + z * 8)
    pleats = np.cos(8 * angle + phase + z * 6) + 0.5 * np.sin(5 * angle - phase)
    crease = z - 0.064 + 0.019 * np.sin(3 * angle + fit) + 0.04 * x
    gather = np.exp(-(crease / 0.074) ** 2) * (0.002 + 0.010 * np.cos(68 * crease))
    release = np.clip(z / 0.065, 0, 1)
    slack = 0.013 + 0.014 * depth + gather + (0.003 + 0.006 * depth) * pleats
    return scale * (0.011 + 0.008 * depth + (0.5 + 0.5 * fit) * slack * (0.5 + 0.5 * release))


def _leg_swing_mask(lateral, sign):
    """Distribute thigh swing across the joining panel without a hard crease."""
    weight = np.clip(sign * lateral / 0.035, 0, 1)
    return weight ** 2 * (3 - 2 * weight)


def _cloth_lag(points, fps, cuts):
    """Velocity relative to a short trailing mean, reset across play discontinuities."""
    vel = np.diff(points, axis=0, prepend=points[:1]) * fps
    lag = np.zeros_like(vel, dtype=float)
    decay = np.exp(-1.0 / (0.105 * fps))
    for i in range(1, len(points)):
        # Two samples are needed for the first velocity in each play.
        if i == 1 or (cuts is not None and (cuts[i] or cuts[i - 1])):
            continue
        lag[i] = decay * (lag[i - 1] + vel[i - 1] - vel[i])
    return lag


def _waist_panel(verts, skin, weights, names, hip_z, scale, jersey, body):
    """Span both hips with one panel, including the unstitched edge of the jersey."""
    x, y, z = skin.T
    height = (z - hip_z) / scale
    # A continuous waistband follows the pelvis. Release the thighs
    # progressively below it so a lifted knee cannot fold the shirt in half.
    band = np.clip((0.21 - height) / 0.165, 0, 1)
    band *= np.clip((height + 0.16) / 0.14, 0, 1)
    band = band ** 2 * (3 - 2 * band)
    rear = np.clip((y / scale + 0.060) / 0.14, 0, 1)
    # Keep the overlapping front edges on the same bone while a knee
    # rises. Hand control back to the thigh below the waist.
    belt = np.clip((height + 0.085) / 0.095, 0, 1)
    share = band * (0.38 + 0.55 * (rear + (1 - rear) * belt))
    for side in ("l", "r"):
        thigh = names.index("thigh_" + side)
        transfer = weights[:, thigh] * share
        weights[:, thigh] -= transfer
        weights[:, names.index("pelvis")] += transfer

    # Fit the two layers to the same hip section. The section spans the
    # centre hollow, where following individual skin normals inverts quads.
    rim = body[abs(body[:, 2] - hip_z) < 0.060 * scale]
    if not len(rim):
        return
    # Measure at the belt line. Below it the section already widens over
    # the thighs. Avoid carrying that extra width up onto the torso.
    width = max(float(np.max(abs(rim[:, 0]) - 0.20 * abs(rim[:, 2] - hip_z))), 1e-6)
    front, back = rim[:, 1].min(), rim[:, 1].max()
    center = (back + front) / 2 if front < 0 < back else 0.0
    depth = max(back - center, 1e-6)
    u, v = x / width, (y - center) / depth
    a = np.arctan2(v, u)
    # Let the panel taper immediately above the hip. Carrying full seat
    # depth up the back makes a horizontal roll just below the number.
    taper = np.clip(height, 0, 0.16)
    ease = scale * (0.021 + 0.003 * np.sin(7 * a + height * 8)) if jersey else 0.002 * scale
    # In front, make room for the abdomen instead of cinching the hem
    # under it. A small amount of slack there also clears the rising thigh.
    radius = ease + scale * ((0.08 - 0.22 * rear) if jersey else -0.14) * taper
    radius += scale * np.maximum(-height, 0) * (0.08 + 0.12 * np.cos(a) ** 2)
    # Keep the target outside fuller sections without tracing hollows.
    # Release the inner legs before the two panels split at the crotch.
    distance = np.hypot(u, v)
    gap = scale * (0.014 if jersey else 0.001)
    rx = np.maximum(width + radius, width * distance + gap)
    ry = np.maximum(depth + radius, depth * distance + gap)
    blend = band * np.clip((distance - 0.25) / 0.32, 0, 1)
    outer = np.maximum(abs(x) / scale - 0.01, y / scale)
    blend *= np.clip(np.maximum(height + 0.10, outer) / 0.05, 0, 1)
    verts[:, 0] += blend * (rx * np.cos(a) - verts[:, 0])
    verts[:, 1] += blend * (ry * np.sin(a) + center - verts[:, 1])
    if jersey:
        # Preserve the rounded edge from _fit_shell_edges and compensate for
        # the lower front cut. Fade the lift smoothly into the torso panel.
        lift = np.clip((0.04 - y / scale) / 0.16, 0, 1)
        verts[:, 2] += band * scale * (0.016 + 0.010 * lift + 0.003 * np.sin(4 * a))


def _drape_jersey(verts, skin, normals, polys, clearance, hip_z, chest_z, tree):
    depth = np.clip((chest_z - skin[:, 2]) / (chest_z - hip_z), 0, 1)
    amount = np.clip(1 - abs(skin[:, 0]) / max(0.55 * abs(skin[:, 0]).max(), 1e-9), 0, 1) * np.clip(depth * 4, 0, 1)
    amount[np.unique(_boundary_edges(polys))] = 0
    direction = np.zeros_like(verts)
    direction[:, 1] = np.where(skin[:, 1] < (skin[:, 1].max() + skin[:, 1].min()) / 2, -1, 1)
    verts += (direction - normals) * (clearance * amount)[:, None]
    _bridge_hollows(verts, polys, direction, amount)
    for i in np.flatnonzero(amount > 0):
        point, normal, _, _ = tree.find_nearest(verts[i])
        outward = np.asarray(normal)
        verts[i] += max(0.0, 0.5 * clearance[i] - (verts[i] - np.asarray(point)) @ outward) * outward


def _tailor_openings(verts, weights, ease, polys, uvs, fabric_faces, chest_z):
    G, _ = _edge_graph(len(verts), polys, verts)
    med = float(np.median(G.data))
    rim = np.unique(_boundary_edges(polys[:fabric_faces]))
    field = np.minimum(dijkstra(G, directed=False, indices=rim[verts[rim, 2] > chest_z], min_only=True, limit=4 * med), 4 * med)
    field[np.unique(np.concatenate(polys[fabric_faces:]))] *= -1
    pinned = np.unique(_boundary_edges(polys))
    C = G.copy()
    C.data = 1.0 / np.maximum(C.data, 1e-7)
    W = _row_normalize(C)
    for _ in range(10):
        sm = W @ field
        sm[pinned] = field[pinned]
        field = 0.5 * (field + sm)
    eps = 1e-4 * med
    field[np.abs(field) < eps] = eps
    cut_v, cut_w, cut_e, faces, loops, skin, cut = list(verts), list(weights), list(ease), [], [], [], {}
    for face, uv in zip(polys, uvs):
        inside = field[face] >= 0
        if inside.all() or not inside.any():
            faces.append(face)
            loops.append(uv)
            skin.append(not inside.any())
            continue
        for k in range(1, len(face) - 1):
            tri, tex, panels, coords = face[[0, k, k + 1]], uv[[0, k, k + 1]], [[], []], [[], []]
            for j, b in enumerate(tri):
                a, side = tri[j - 1], int(field[b] < 0)
                if side != int(field[a] < 0):
                    pair, t = (min(a, b), max(a, b)), field[a] / (field[a] - field[b])
                    if pair not in cut:
                        cut[pair] = len(cut_v)
                        cut_v.append(verts[a] + t * (verts[b] - verts[a]))
                        cut_w.append(weights[a] + t * (weights[b] - weights[a]))
                        cut_e.append(ease[a] + t * (ease[b] - ease[a]))
                    st = tex[j - 1] + t * (tex[j] - tex[j - 1])
                    for half in (0, 1):
                        panels[half].append(cut[pair])
                        coords[half].append(st)
                panels[side].append(b)
                coords[side].append(tex[j])
            for half in (0, 1):
                if panels[half]:
                    faces.append(np.array(panels[half]))
                    loops.append(coords[half])
                    skin.append(bool(half))
    return np.array(cut_v), np.array(cut_w), np.array(cut_e), faces, loops, np.array(skin)


def _binding_distance(verts, polys):
    """Rest distance to the cut, including armholes and irregular hems."""
    dist = np.full(len(verts), 0.10)
    for a, b in _boundary_edges(polys):
        e = verts[b] - verts[a]
        t = np.clip(((verts - verts[a]) @ e) / max(e @ e, 1e-12), 0, 1)
        dist = np.minimum(dist, np.linalg.norm(verts - verts[a] - t[:, None] * e, axis=1))
    return dist


def _shorts_weights(weights, names):
    for side in ("l", "r"):
        calf = names.index("calf_" + side)
        weights[:, names.index("thigh_" + side)] += weights[:, calf]
        weights[:, calf] = 0
    return weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)


def _drape_shorts_join(verts, hip_z, scale):
    """Span the crotch with a dropped panel between the two flared legs."""
    x, y, z = verts.T
    depth = (hip_z - z) / scale
    belt = y[(depth > -0.03) & (depth < 0.04)]
    if not len(belt):
        return
    # Ease the front panel down and forward. Using a monotone remap
    # through the depth keeps the inner faces in order and the seat taut.
    span = np.ptp(belt)
    u = np.clip((y - belt.min()) / max(span, 1e-6), 0, 1)
    join = np.clip(1 - abs(x) / (0.19 * scale), 0, 1)
    join *= np.clip(depth / 0.095, 0, 1) * np.clip((0.28 - depth) / 0.15, 0, 1)
    join = join ** 2 * (3 - 2 * join)
    y += join * span * (u / (1 + 12 * (1 - u) ** 4) - u)
    z -= join * (0.05 * (1 - u)) * scale


def _shorts_relaxation(depth):
    """Leave the waistband and leg openings pinned while the seat bends."""
    return np.clip((depth + 0.015) / 0.070, 0, 1) * np.clip((0.22 - depth) / 0.08, 0, 1)


def _blend_seat(verts, weights, polys, hip_z, scale):
    """Ease the turn from the waist into each moving thigh, leaving cuffs and belt fixed."""
    depth = (hip_z - verts[:, 2]) / scale
    mask = np.clip((depth + 0.02) / 0.075, 0, 1) * np.clip((0.21 - depth) / 0.085, 0, 1)
    ids = np.flatnonzero(mask > 0)
    if not len(ids):
        return
    graph, _ = _edge_graph(len(verts), polys)
    mean = _row_normalize(graph[ids])
    cols = np.flatnonzero(weights.any(axis=0))
    # Diffuse both fields together. Blending the shape alone leaves a
    # sharp line when the thigh rotates out from underneath the pelvis.
    panel = np.column_stack((verts, weights[:, cols]))
    for _ in range(14):
        panel[ids] += (0.55 * mask[ids, None]) * (mean @ panel - panel[ids])
    verts[ids] = panel[ids, :3]
    weights[np.ix_(ids, cols)] = panel[ids, 3:]


def _flare_shorts(verts, normals, polys, face_uvs, weights, ease, off, hip_z, knee_z, scale, fit):
    skin = verts - normals * (off * ease)[:, None]
    depth = np.clip((hip_z - skin[:, 2]) / (hip_z - knee_z), 0, 1)
    edges = _boundary_edges(polys)
    edges = edges[np.all(depth[edges] > 0.45, axis=1)]
    rim = np.unique(edges)
    inner, radial, tuck = dict(zip(rim, range(len(verts), len(verts) + len(rim)))), np.zeros_like(verts), np.zeros(len(verts))
    for sign in (-1, 1):
        leg, loop = (sign * skin[:, 0] > 0) & (depth > 0), rim[sign * skin[rim, 0] > 0]
        if not len(loop):
            continue
        center, mean_z = skin[loop, :2].mean(0), skin[loop, 2].mean()
        mid = leg & (depth > 0.25) & (depth < 0.5)
        axis = ((skin[mid, :2].max(0) + skin[mid, :2].min(0)) / 2 - center) / (skin[mid, 2].mean() - mean_z) if mid.any() else np.zeros(2)
        centers = center + (skin[leg, 2:3] - mean_z) * axis
        radial[leg, :2] = _nrm(skin[leg, :2] - centers)
        t = np.clip(depth[leg] / 0.65, 0, 1)
        t = t ** 2 * (3 - 2 * t)
        inward, gap = np.maximum(-sign * radial[leg, 0], 0), np.full(len(t), (0.018 + 0.030 * fit) * scale)
        if mid.any():
            sec = skin[mid, :2] - (center + (skin[mid, 2:3] - mean_z) * axis)
            gap += 0.72 * np.maximum((radial[leg, :2] @ sec.T).max(1) - np.linalg.norm(skin[leg, :2] - centers, axis=1), 0)
        # Loose panels break into long, oblique flutes around each thigh.
        angle = np.arctan2(radial[leg, 1], sign * radial[leg, 0])
        phase = 4 * fit + sign * depth[leg] * 2.7
        gap += scale * (0.013 * np.cos(5 * angle + phase) + 0.008 * np.sin(3 * angle - phase) - 0.006)
        gap = np.minimum(np.maximum(gap, 0.008 * scale) * (1 - 0.50 * inward ** 2), np.maximum(abs(skin[leg, 0]) - 0.005 * scale, 0) / np.maximum(inward, 1e-9))
        verts[leg] += t[:, None] * (skin[leg] + radial[leg] * gap[:, None] - verts[leg])
        tuck[leg] = np.minimum(0.011 * scale, 0.48 * gap)
        near = np.flatnonzero(leg & (skin[:, 2] < mean_z + 0.10 * scale))
        closest = loop[np.argmax(radial[near] @ radial[loop].T, axis=1)]
        verts[near, 2] += np.clip(1 - (skin[near, 2] - skin[closest, 2]) / (0.10 * scale), 0, 1) * (mean_z - skin[closest, 2])
        # Keep a small uneven break where the lower edge hangs away
        # from the quadriceps. The turned-in hem uses the same offset.
        break_z = 0.009 * np.cos(3 * angle + sign * fit) + 0.006 * np.sin(5 * angle - fit)
        verts[leg, 2] += scale * break_z * np.clip((depth[leg] - 0.5) / 0.3, 0, 1)
    _bridge_hollows(verts, polys, radial, np.clip(depth * 2, 0, 1))
    # Span the centre back instead of tracing the anatomical cleft.
    across = np.zeros_like(verts)
    across[:, 1] = np.sign(skin[:, 1] + 0.015 * scale)
    bridge = np.clip(1 - abs(skin[:, 0]) / (0.15 * scale), 0, 1) * np.clip(2.6 - depth * 6, 0, 1)
    _bridge_hollows(verts, polys, across, bridge)
    lower = depth >= 0.45
    sign = np.sign(skin[lower, 0])
    verts[lower, 0] = sign * np.maximum(sign * verts[lower, 0], 0.005 * scale)
    inner_v = verts[rim] - radial[rim] * tuck[rim, None]
    inner_v[:, 2] += 0.010 * scale
    boundary = set(map(tuple, edges))
    for face, uv in zip(polys.copy(), face_uvs.copy()):
        for i, b in enumerate(face):
            a = face[i - 1]
            if (min(a, b), max(a, b)) in boundary:
                polys.append([b, a, inner[a], inner[b]])
                inset = 0.15 * (uv.mean(axis=0) - (uv[i - 1] + uv[i]) / 2)
                face_uvs.append([uv[i], uv[i - 1], uv[i - 1] + inset, uv[i] + inset])
    return np.vstack((verts, inner_v)), np.vstack((weights, weights[rim])), np.r_[ease, ease[rim]]


def _shell_geometry(V, N, counts, fv, fuv, uvs, face_ids, off, surface, skin_weights, names,
                    cuff_bones=(), uniform_ease=None, shorts_hem=None, jersey_torso=None, strip_ids=()):
    starts, face_ids = np.r_[0, np.cumsum(counts)[:-1]], np.asarray(face_ids, int)
    fl = [fv[starts[f]:starts[f] + counts[f]] for f in face_ids]
    fu = [uvs[fuv[starts[f]:starts[f] + counts[f]]] for f in face_ids]
    used = np.unique(np.concatenate(fl))
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    off_v = np.broadcast_to(np.asarray(off, float), (len(V),))[used]
    polys = [remap[f] for f in fl]
    verts, weights = _fit_shell_edges(V, N, used, polys, off_v, surface, skin_weights, cuff_bones, uniform_ease)
    seam_ease = uniform_ease[used] if uniform_ease is not None else None
    if jersey_torso is not None or shorts_hem is not None:
        # Hands on the rest rig can reach hip height. Measure only the pelvis.
        hips = V[skin_weights[:, names.index("pelvis")] > 0.1]
    if jersey_torso is not None:
        hip_z, chest_z, scale = jersey_torso
        _drape_jersey(verts, V[used], N[used], polys, off_v * seam_ease, hip_z, chest_z, surface[0])
        _waist_panel(verts, V[used], weights, names, hip_z, scale, True, hips)
    if shorts_hem is not None:
        weights = _shorts_weights(weights, names)
        verts, weights, seam_ease = _flare_shorts(verts, N[used], polys, fu, weights, seam_ease, off_v, *shorts_hem)
        _waist_panel(verts[:len(used)], V[used], weights[:len(used)], names, shorts_hem[0], shorts_hem[2], False, hips)
        _blend_seat(verts, weights, polys, shorts_hem[0], shorts_hem[2])
        _drape_shorts_join(verts, shorts_hem[0], shorts_hem[2])
    skin_patch = None
    if len(strip_ids):
        extra = [fv[starts[f]:starts[f] + counts[f]] for f in strip_ids]
        added = np.setdiff1d(np.concatenate(extra), used)
        remap[added] = len(used) + np.arange(len(added))
        verts, weights, seam_ease = np.vstack((verts, V[added])), np.vstack((weights, skin_weights[added])), np.r_[seam_ease, np.zeros(len(added))]
        polys.extend(remap[f] for f in extra)
        fu.extend(uvs[fuv[starts[f]:starts[f] + counts[f]]] for f in strip_ids)
        verts, weights, seam_ease, polys, fu, skin = _tailor_openings(verts, weights, seam_ease, polys, fu, len(face_ids), jersey_torso[1])
        src_ids = np.r_[used, added]
        body_ids = np.r_[src_ids, len(V) + np.arange(len(verts) - len(src_ids))]
        bare = [f for f, k in zip(polys, skin) if k]
        p_ids = np.unique(np.concatenate(bare))
        skin_patch = (body_ids[p_ids], verts[p_ids], weights[p_ids], [body_ids[f] for f in bare], [uv for uv, k in zip(fu, skin) if k])
        polys, fu = [f for f, k in zip(polys, skin) if not k], [uv for uv, k in zip(fu, skin) if not k]
        cloth = np.unique(np.concatenate(polys))
        polys, verts, weights, seam_ease = [np.searchsorted(cloth, f) for f in polys], verts[cloth], weights[cloth], seam_ease[cloth]
        edges = _boundary_edges(polys)
        seam_ease[np.unique(edges[np.all(verts[edges, 2] > jersey_torso[1], axis=1)])] = 0
    return (verts, weights, seam_ease, polys, fu), skin_patch


def _dominant_bone(n_verts, w_vert, w_bone, w_val):
    """Per-vertex bone with the largest weight (-1 if unweighted); ties go to the later weight entry.

    Each vertex is written exactly once, so the result does not depend on NumPy's handling of repeated indices."""
    w_vert = np.asarray(w_vert)
    dom = np.full(n_verts, -1)
    if not len(w_vert):
        return dom
    order = np.lexsort((np.arange(len(w_vert)), np.asarray(w_val), w_vert))  # by vertex, then weight, then entry index
    last = order[np.r_[w_vert[order][1:] != w_vert[order][:-1], True]]
    dom[w_vert[last]] = np.asarray(w_bone)[last]
    return dom


def _compact_vertices(n_verts, faces):
    """Drop vertices no face references: returns (kept old indices in original order, faces with remapped indices)."""
    used = np.zeros(n_verts, bool)
    for f in faces:
        used[np.asarray(f, np.int64)] = True
    keep = np.flatnonzero(used)
    remap = np.full(n_verts, -1, np.int64)
    remap[keep] = np.arange(len(keep))
    return keep, [tuple(int(i) for i in remap[np.asarray(f, np.int64)]) for f in faces]


def _body_geometry(V, skin_weights, faces, face_uvs, face_mat, kept, skin_patch):
    body_faces, body_uv, body_mats, verts, weights = [faces[i] for i in kept], [face_uvs[i] for i in kept], face_mat[kept], V, skin_weights
    if skin_patch is not None:
        ids, coords, pw, sf, suv = skin_patch
        new = ids >= len(V)
        verts, weights = np.vstack((V, coords[new])), np.vstack((skin_weights, pw[new]))
        verts[ids], weights[ids] = coords, pw
        body_faces.extend(sf)
        body_uv.extend(suv)
        body_mats = np.r_[body_mats, np.zeros(len(sf), int)]
    return verts, weights, body_faces, body_uv, body_mats


class _Regions:
    """Garment / accessory face sets computed from skin weights and rest positions."""

    def __init__(self, d, V, s):
        self.names, self.V, self.s, self.sock_limit = [str(n) for n in d["bone_names"]], V, s, {}
        self.dom = np.array(self.names + [""])[_dominant_bone(len(V), d["w_vert"], d["w_bone"], d["w_val"])]
        self.heads, self.tails = dict(zip(self.names, d["bone_heads"] * s)), dict(zip(self.names, d["bone_tails"] * s))
        self.counts, self.fv, self.fmat = d["face_counts"], d["face_verts"], d["face_mat"]
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]

    def t(self, bone):
        h, ax = self.heads[bone], self.tails[bone] - self.heads[bone]
        return (self.V - h) @ ax / max(float(ax @ ax), 1e-9)

    def faces(self, vmask, need="any"):
        r = (np.maximum if need == "any" else np.minimum).reduceat(vmask[self.fv].astype(np.int8), self.starts)
        return np.flatnonzero((r > 0) & (self.fmat == 0))

    def limb(self, bone, t0, t1):
        t = self.t(bone)
        return (self.dom == bone) & (t >= t0) & (t <= t1)

    def fit_sock_limits(self, points):
        for side in ("l", "r"):
            h, ax = self.heads[f"calf_{side}"], self.tails[f"calf_{side}"] - self.heads[f"calf_{side}"]
            if len(leg := points[points[:, 0] * h[0] > 0]):
                self.sock_limit[side] = ((leg - h) @ ax).min() / (ax @ ax) - 0.010 * self.s / np.linalg.norm(ax)

    def accessory(self, a):
        k, sd = a["t"], a.get("side", "l")
        if k == "arm_sleeve":
            return self.faces(self.limb(f"upperarm_{sd}", 0.5, 2) | self.limb(f"lowerarm_{sd}", -1, 0.9), "all")
        if k == "wristband":
            return self.faces(self.limb(f"lowerarm_{sd}", 0.74, 0.93), "all")
        if k == "elbow_pad":
            return self.faces(self.limb(f"upperarm_{sd}", 0.8, 2) | self.limb(f"lowerarm_{sd}", -1, 0.22), "all")
        if k == "knee_sleeve":
            return self.faces(self.limb(f"thigh_{sd}", 0.78, 2) | self.limb(f"calf_{sd}", -1, 0.24), "all")
        if k == "leg_sleeve":
            return self.faces(self.limb(f"thigh_{sd}", 0.62, 2) | self.limb(f"calf_{sd}", -1, min(0.78, self.sock_limit.get(sd, 1.0))), "all")
        if k == "tights":
            m = np.zeros(len(self.V), bool)
            for q in ("l", "r"):
                m |= self.limb(f"thigh_{q}", 0.25, 2) | self.limb(f"calf_{q}", -1, min(a.get("to", 0.12), self.sock_limit.get(q, np.inf)))
            return self.faces(m, "all")
        if k == "undershirt":
            m = np.zeros(len(self.V), bool)
            for q in ("l", "r"):
                m |= self.limb(f"upperarm_{q}", -1, a.get("to", 0.5)) | (self.dom == f"clavicle_{q}")
            return self.faces(m, "all")
        return np.zeros(0, int)

    def shorts(self, length):
        z, knee_z = self.V[:, 2], 0.5 * (self.heads["calf_l"][2] + self.heads["calf_r"][2])
        m = np.isin(self.dom, ["pelvis", "thigh_l", "thigh_r"]) & (z <= self.heads["pelvis"][2] + 0.12 * self.s)
        above = np.minimum.reduceat(z[self.fv], self.starts) >= knee_z + np.clip(length, 0.045, 0.12) * self.s
        panels = self.faces(m)
        return panels[above[panels]]


def _sock_cuff_faces(verts, faces, ankle_z):
    G, _ = _edge_graph(len(verts), faces)
    _, labels = connected_components(G, directed=False)
    floor = verts[:, 2].min()
    high = np.unique(labels[verts[:, 2] > ankle_z + 0.06])
    good = {int(c) for c in high if verts[labels == c, 2].min() > floor + 0.015}
    return np.array([int(labels[face[0]]) in good for face in faces])


def _face_landmarks(V, d, names):
    counts, fv, fmat = d["face_counts"], d["face_verts"], d["face_mat"]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    eye_v = np.unique(np.concatenate([fv[s_:s_ + c] for s_, c, m in zip(starts, counts, fmat) if m == 1]))
    body_v = np.unique(np.concatenate([fv[s_:s_ + c] for s_, c, m in zip(starts, counts, fmat) if m == 0]))
    head_v = np.intersect1d(np.unique(d["w_vert"][(d["w_bone"] == names.index("head")) & (d["w_val"] > 0.5)]), body_v)
    out = {}
    for side, sgn in (("l", 1), ("r", -1)):
        ev = eye_v[V[eye_v, 0] * sgn > 0]
        out[f"{side}_eye"] = ev[np.argsort(V[ev, 1])[:max(3, len(ev) // 4)]].tolist()
    eye_z, Hh = float(V[eye_v, 2].mean()), V[head_v]
    cand = head_v[(np.abs(Hh[:, 0]) < 0.015) & (Hh[:, 2] > eye_z - 0.07) & (Hh[:, 2] < eye_z - 0.01)]
    band = head_v[(Hh[:, 2] > eye_z - 0.05) & (Hh[:, 2] < eye_z + 0.01)]
    out.update(nose=cand[np.argsort(V[cand, 1])[:3]].tolist(), l_ear=band[np.argsort(-V[band, 0])[:6]].tolist(),
               r_ear=band[np.argsort(V[band, 0])[:6]].tolist(), head_top=head_v[np.argsort(-Hh[:, 2])[:5]].tolist())
    return {k: [int(i) for i in v] for k, v in out.items() if len(v)}


__all__ = [
    "_Regions", "_body_geometry", "_boundary_edges", "_bridge_hollows", "_cuff_planes",
    "_drape_jersey", "_face_landmarks", "_fit_shell_edges", "_flare_shorts", "_jersey_offset",
    "_binding_distance", "_cloth_lag", "_leg_swing_mask", "_nrm", "_poly_edges", "_round_shell_edges", "_sew_uniform",
    "_shell_geometry", "_shoe_weights", "_shorts_weights", "_sock_cuff_faces", "_tailor_openings",
    "_triangulate", "_unit", "_vertex_normals",
]
