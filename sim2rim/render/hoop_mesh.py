"""Backboard markings and the shared-knot mesh of a basketball net."""
import math

import numpy as np


def square_bars(width=0.59, height=0.45, stroke=0.05):
    """Centre Y/Z and size Y/Z of each strip; height is between the horizontal centre lines."""
    return ((0, height/2, width, stroke), (0, -height/2, width, stroke),
            ((width-stroke)/2, 0, stroke, height-stroke), (-(width-stroke)/2, 0, stroke, height-stroke))


def led_perimeter(court, inset=0.032, width=0.028):
    """A closed ribbon on the front face, inset from the actual board profile."""
    w, z, h = court.backboard_width/2, court.backboard_bottom, court.backboard_height
    profile = (court.fan_profile() if court.board_shape == "fan" else
               np.array([[-w, z], [w, z], [w, z+h], [-w, z+h]]))
    # Intersect neighboring parallel inset edges for gap-free mitered corners.
    edge = np.roll(profile, -1, axis=0) - profile
    normal = np.column_stack((-edge[:, 1], edge[:, 0])) / np.linalg.norm(edge, axis=1)[:, None]
    prev = np.roll(normal, 1, axis=0)
    offset = (normal + prev) / (1 + (normal * prev).sum(axis=1))[:, None]
    count = len(profile)
    yz = np.vstack([profile + inset*offset, profile + (inset+width)*offset])
    faces = [(i, (i+1) % count, count+(i+1) % count, count+i) for i in range(count)]
    return yz, faces


def keyframe_buzzer(socket, remaining):
    """Switch emission at clock transitions without interpolating between display frames."""
    previous = None
    for frame, seconds in enumerate(remaining, 1):
        strength = 18.0 if seconds is not None and seconds <= 0 else 0.0
        if strength != previous:
            socket.default_value = strength
            socket.keyframe_insert(data_path="default_value", frame=frame)
            previous = strength
    if previous is not None:
        tree = socket.id_data
        curve = tree.animation_data.action.fcurve_ensure_for_datablock(tree, socket.path_from_id("default_value"))
        for key in curve.keyframe_points:
            key.interpolation = "CONSTANT"


def net_cords(rim, radius, depth, gauge):
    """Give each diamond junction one shared cross-section per incident cord.

    The two cords at a hem knot turn back into the mesh. All four at an
    interior knot share the inside/outside vertices and the corners between
    adjacent strands, including across the circumferential seam.
    """
    count, levels = 12, 6
    centers, neighbors, edges = [], [], []
    for row in range(levels + 1):
        t = row / levels
        r = 0.102 + (radius - 0.102) * (1-t)**1.25
        for i in range(count):
            a = math.tau * (i + 0.5 * (row % 2)) / count
            centers.append(rim + np.array([r*math.cos(a), r*math.sin(a), -depth*t]))
            neighbors.append([])
            if row:
                v = row*count + i
                for col in (i, (i + (1 if row % 2 else -1)) % count):
                    u = (row-1)*count + col
                    neighbors[u].append(v)
                    neighbors[v].append(u)
                    edges.append((u, v))

    verts, rows, faces, ports = [], [], [], {}
    for k, center in enumerate(centers):
        radial = center - rim
        radial[2] = 0
        radial /= np.linalg.norm(radial)
        tangent = np.array([-radial[1], radial[0], 0.])
        angles = []
        for j in neighbors[k]:
            delta = centers[j] - center
            angles.append((math.atan2(delta[2], delta @ tangent), j))
        angles.sort()
        outer = len(verts)
        verts.extend([center + gauge*radial, center - gauge*radial])
        for i, (angle, j) in enumerate(angles):
            arc = (angles[(i+1) % len(angles)][0] - angle) % math.tau
            mid = angle + arc/2
            corner = math.cos(mid)*tangent + np.array([0., 0., math.sin(mid)])
            verts.append(center + gauge*corner / max(math.sin(arc/2), 0.5))
            ports[k, j] = (outer, outer+2+i, outer+1, outer+2+(i-1) % len(angles))
        rows.extend([k//count / levels] * (len(angles)+2))
    for u, v in edges:
        a = ports[u, v]
        b = ports[v, u]
        for i in range(4):
            j = (i+1) % 4
            faces.append((a[i], b[-i], b[-j], a[j]))
    return np.asarray(verts), faces, np.asarray(rows)


def net_shape_offsets(rest, rim, row):
    """Shape-key displacements shared by all strands at a given course."""
    radial = rest[:, :2] - rim[:2]
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-8)
    bend = row * row * (3 - 2 * row)
    zero = np.zeros_like(row)
    return (np.column_stack((bend, zero, zero)), np.column_stack((zero, bend, zero)),
            np.column_stack((zero, zero, row**1.3)), np.column_stack((radial * row[:, None]**1.7, zero)))
