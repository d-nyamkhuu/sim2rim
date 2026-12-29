"""Original procedural hardwood court, baskets, padded surrounds and ball."""

import math
from math import cos, pi, sin, tau

import bpy
import numpy as np
from mathutils import Vector

from ..engine.dimensions import board_faces


def link(name, data):
    item = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(item)
    return item


def material(name, hexcode, rough=0.5, glow=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    rgb = tuple((v / 255.0) ** 2.2 for v in bytes.fromhex(hexcode)) + (1.0,)
    bsdf.inputs["Base Color"].default_value = rgb
    bsdf.inputs["Roughness"].default_value = rough
    if glow:
        bsdf.inputs["Emission Color"].default_value = rgb
        bsdf.inputs["Emission Strength"].default_value = glow
    return m


def geometry(name, v, f, mats, ids=None, smooth=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v, [], f)
    for mat in mats:
        mesh.materials.append(mat)
    if ids is not None:
        mesh.polygons.foreach_set("material_index", np.asarray(ids, dtype="i"))
    if smooth:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    mesh.update()
    return link(name, mesh)


class Batch:
    """Batch the static paint, trim, stands and floor into one object."""

    def __init__(self):
        self.v, self.f, self.m, self.idx = [], [], [], []

    def face(self, verts, mat):
        self.f.append(tuple(range(len(self.v), len(self.v) + len(verts))))
        self.v.extend(verts)
        if mat not in self.m:
            self.m.append(mat)
        self.idx.append(self.m.index(mat))

    def rect(self, x, y, w, d, z, mat):
        self.face(
            [
                (x + u * w * 0.5, y + v * d * 0.5, z)
                for u, v in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            ],
            mat,
        )

    def box(self, x, y, z, w, d, h, mat):
        corners = [
            (x + u * w * 0.5, y + v * d * 0.5, z + t * h * 0.5)
            for t in (-1, 1)
            for u, v in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ]
        for face in [
            (4, 5, 6, 7),
            (3, 2, 1, 0),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ]:
            self.face([corners[i] for i in face], mat)

    def arc(self, x, y, r, w, z, mat, a=0, b=tau):
        count = max(16, int((b - a) * 24))
        for i in range(count):
            t = a + (b - a) * i / count
            u = a + (b - a) * (i + 1) / count
            self.face(
                [
                    (x + (r + dw) * cos(q), y + (r + dw) * sin(q), z)
                    for q, dw in [(t, -w / 2), (t, w / 2), (u, w / 2), (u, -w / 2)]
                ],
                mat,
            )

    def finish(self):
        return geometry("Court", self.v, self.f, self.m, self.idx)


def tube(name, paths, r, mat):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = r
    data.bevel_resolution = 2
    data.materials.append(mat)
    for path in paths:
        spline = data.splines.new("POLY")
        spline.points.add(len(path) - 1)
        for pt, xyz in zip(spline.points, path):
            pt.co = (*xyz, 1)
    return link(name, data)


def ball(radius):
    seam = radius - .002
    leather = material("Leather", "f35915", 0.56)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=radius)
    obj = bpy.context.object
    obj.name = "Ball"
    obj.data.materials.append(leather)
    for p in obj.data.polygons:
        p.use_smooth = True
    seams = material("Rubber", "201613")
    theta = np.linspace(0, tau, 97)
    paths = [
        [(seam * cos(t), seam * sin(t), 0.0) for t in theta],
        [(seam * cos(t), 0.0, seam * sin(t)) for t in theta],
    ]
    for side in (-1, 1):
        path = []
        for t in theta:
            a = side * (0.46 + 0.72 * sin(t) ** 2)
            path.append(
                (seam * cos(a) * cos(t), seam * sin(a), seam * cos(a) * sin(t))
            )
        paths.append(path)
    tube("Channels", paths, 0.0035, seams).parent = obj
    return obj


def build(dimensions, venue="arena"):
    palette = {
        "arena": ("10253f", "27657b", "17283b", "193756"),
        "practice": ("255648", "448572", "20363c", "14493e"),
        "outdoor": ("355369", "d66743", "fbedd2", "264259"),
        "showcase": ("1b1430", "623887", "f2be63", "4c3469"),
    }
    base, lane_color, line, pad = palette[venue]
    rim = dimensions.rim
    lane = dimensions.lane_width
    distance = dimensions.free_throw
    batch = Batch()
    floor = material("Surround", base, 0.31)
    paint = material("Lane", lane_color, 0.37)
    ink = material("Court lines", line, 0.45)
    white = material("Ivory", "fff6de")
    copper = material("Copper", "fc8b4a")
    blue = material("Padding", pad)
    metal = material("Frame", "acbeca", 0.24)
    net = material("Cord", "fff9ee", 0.62)
    red = material("Hoop", "f6470c", 0.32)
    strip = material("Light bars", "a5e6ff", glow=3)
    dark = material("Concrete", "091425")
    planks = [
        material("Maple", h, 0.32)
        for h in (
            "ce955d",
            "d9a469",
            "daa66d",
            "d7a164",
            "d09d63",
            "e0ad73",
            "e0ad75",
            "dfae78",
        )
    ]
    rng = np.random.default_rng(13)
    X, Y = dimensions.length / 2, dimensions.width / 2
    batch.rect(0, 0, 40, 26, -0.01, floor)
    batch.rect(0, 0, 2 * X, 2 * Y, -0.002, planks[0])
    if venue == "outdoor":
        batch.rect(0, 0, 2 * X, 2 * Y, 0, material("Acrylic surfacing", "45868a", 0.80))
    if venue == "showcase":
        planks = [
            material("Smoked oak", h, 0.28)
            for h in ("3b2840", "412f4a", "39273f", "36283f")
        ]
    for y in np.linspace(-Y, Y, 101)[:-1] if venue != "outdoor" else []:
        x = -X
        while x < X:
            step = min(
                X - x, rng.uniform(0.1, 1.8) if x == -X else rng.uniform(1.3, 2.35)
            )
            batch.rect(
                x + step / 2,
                y + Y / 100,
                max(0.0001, step - 0.003),
                2 * Y / 100 - 0.002,
                0,
                planks[int(rng.integers(len(planks)))],
            )
            x += step
    batch.rect(0, 0, dimensions.line_width, Y * 2, 0.002, ink)
    batch.arc(0, 0, dimensions.circle, dimensions.line_width, 0.003, ink)
    if dimensions.inner_circle_radius:
        batch.arc(0, 0, dimensions.inner_circle_radius, dimensions.line_width, 0.005, white)
    surrounds = []
    for s in (-1, 1):
        x = abs(rim[0]) * s
        h = rim[2]
        ft = (X - distance) * s
        batch.rect(0, s * Y, X * 2, dimensions.line_width, 0.006, white)
        batch.rect(s * X, 0, dimensions.line_width, Y * 2, 0.006, white)
        batch.rect(s * (X - distance / 2), 0, distance, lane, 0.001, paint)
        batch.rect(ft, 0, dimensions.line_width, lane, 0.003, white)
        batch.arc(ft, 0, dimensions.ft_circle_radius, dimensions.line_width, 0.004, white)
        a = math.asin(dimensions.corner / dimensions.arc)
        theta = pi if s == 1 else 0
        batch.arc(x, 0, dimensions.arc, dimensions.line_width, 0.003, ink, theta - a, theta + a)
        batch.arc(
            x,
            0,
            dimensions.restricted,
            dimensions.line_width,
            0.003,
            white,
            theta - pi / 2,
            theta + pi / 2,
        )
        corner = abs(x) - dimensions.arc * cos(a)
        for d in (-1, 1):
            batch.rect(
                s * (X - distance / 2), d * lane / 2, distance, dimensions.line_width, 0.003, white
            )
            batch.rect(
                s * (X + corner) / 2,
                d * dimensions.corner,
                X - corner,
                dimensions.line_width,
                0.003,
                ink,
            )
            batch.rect(s * (X - dimensions.hash_from_baseline), d * (Y - 0.45), dimensions.line_width, 0.90, 0.003, ink)
            batch.rect((x + s * dimensions.board) / 2, d * dimensions.restricted,
                       dimensions.setback, dimensions.line_width, .003, white)
            positions, mark = dimensions.lane_marks
            for dx in positions:
                batch.rect(
                    s * (X - dx), d * (lane / 2 + mark / 2), dimensions.line_width, mark, 0.004, white
                )
        # Clear acrylic backboard, padded lower edge, frame and target.
        board = s * dimensions.board
        acrylic = material("Acrylic", "90cbdb")
        tree = acrylic.node_tree
        mix = tree.nodes.new("ShaderNodeMixShader")
        mix.inputs[0].default_value = 0.12
        tree.links.new(
            tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1]
        )
        tree.links.new(tree.nodes.get("Principled BSDF").outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], tree.nodes.get("Material Output").inputs[0])
        trim = {"glass": acrylic, "frame": metal, "padding": blue}
        for name, face in board_faces(dimensions, s):
            batch.face(face, trim[name])
        for d in (-1, 1):
            batch.box(board, d * 0.29, h + 0.235, 0.024, 0.040, 0.46, white)
            batch.box(board, 0, h + 0.235 + d * 0.21, 0.024, 0.61, 0.04, white)
        batch.box(board - s * 0.074, 0, h - 0.02, 0.18, 0.16, 0.08, red)
        batch.box(s * (X + 1.25), 0, 1.45, 0.60, 1.04, 2.91, blue)
        batch.box(s * (X + 1.25), 0, 1.9, 0.36, 0.51, 3.8, metal)
        batch.box(
            (board + s * (X + 1.25)) / 2,
            0,
            h + 0.38,
            abs(board - s * (X + 1.25)),
            0.27,
            0.26,
            blue,
        )
        ring = dimensions.rim_radius + dimensions.rim_tube
        tube(
            "Rim",
            [
                [
                    (x + ring * cos(t), ring * sin(t), h)
                    for t in np.linspace(0, tau, 97)
                ]
            ],
            dimensions.rim_tube,
            red,
        )
        paths = []
        for i in range(12):
            for d in (-1, 1):
                paths.append(
                    [
                        (x + r * cos(t), r * sin(t), h - z)
                        for k, (r, z) in enumerate(
                            [
                                (0.229, 0),
                                (0.21, 0.09),
                                (0.177, 0.19),
                                (0.14, 0.28),
                                (0.135, 0.36),
                                (0.145, 0.43),
                            ]
                        )
                        for t in [tau * (i + d * k * 0.5) / 12]
                    ]
                )
        tube("Net", paths, 0.0038, net)
        stands = Batch()
        if venue == "practice":
            plaster = material("Limestone", "e7dfcb")
            windows = material("Clerestory", "e2f6ff", glow=1.8)
            stands.box(0, s * 11, 4, 38, 0.3, 8, plaster)
            for i in range(-16, 17):
                stands.box(i, s * 10.77, 0.98, 0.98, 0.2, 1.96, blue)
                stands.box(i, s * 10.80, 4.0, 0.92, 0.15, 2.55, windows)
                stands.box(i, s * 10.71, 4.0, 1.0, 0.04, 0.055, blue)
            for i in (-11, -4, 4, 11):
                stands.box(i, s * 10.0, 0.43, 4, 0.40, 0.09, planks[0])
                for side in (-1, 1):
                    stands.box(i + 1.75 * side, s * 10.0, 0.21, 0.09, 0.32, 0.42, metal)
        elif venue == "outdoor":
            post = material("Iron", "1d383c")
            hedge = material("Hedge", "305e45")
            stands.box(0, s * 13.0, 0.72, 55, 1.3, 1.45, hedge)
            for i in range(-16, 17):
                stands.box(i * 1.45, s * 11.0, 1.42, 0.061, 0.061, 2.86, post)
            for z in (0.07, 1.42, 2.82):
                stands.box(0, s * 11.0, z, 48, 0.05, 0.05, post)
            for i in range(-140, 141):
                stands.box(i * 0.17, s * 11.0, 1.42, 0.009, 0.01, 2.81, post)
            # Warm, distant apartment blocks, set back beyond the perimeter.
            for i in range(-10, 11):
                h = rng.uniform(4.0, 14.0)
                x = 4.7 * i
                facade = material(
                    "Brick", rng.choice(["be8561", "bc9985", "daa877", "b68979"])
                )
                stands.box(x, s * 33.0, h / 2, 4.67, 7, h, facade)
                for a in range(-1, 2):
                    for row in range(int(h // 1.7)):
                        stands.box(
                            x + a * 1.37,
                            s * 29.45,
                            1.1 + row * 1.7,
                            0.75,
                            0.1,
                            0.84,
                            blue,
                        )
        elif venue == "showcase":
            violet = material("Stage wash", "a375ff", glow=2.0)
            stands.box(0, s * 11.0, 4, 40, 0.3, 8, dark)
            for i in range(-30, 31):
                stands.box(
                    i * 0.64, s * 10.76, 2.5, 0.48, 0.13, 5, blue if i % 4 else paint
                )
                stands.box(
                    i * 0.64,
                    s * 10.66,
                    1.3 + 0.4 * cos(i * 0.52),
                    0.056,
                    0.07,
                    1.7 + 0.8 * cos(i * 0.52),
                    violet if i % 4 else strip,
                )
            for z in (0.22, 4.2):
                stands.box(0, s * 10.7, z, 40, 0.18, 0.025, strip)
        else:
            # Dark, tiered seating outside a strip of luminous floor-level panels.
            stands.box(0, s * 10.6, 0.52, 38, 0.36, 1.05, dark)
            stands.box(0, s * 10.4, 0.965, 38, 0.03, 0.037, strip)
            stands.box(0, s * 10.4, 0.22, 38, 0.03, 0.022, copper)
            for j in range(-9, 10):
                stands.box(
                    j * 2, s * 10.396, 0.6, 1.94, 0.024, 0.60, blue if j % 4 else paint
                )
                for k in (-1, 0, 1):
                    stands.box(
                        j * 2 + 0.18 * k,
                        s * 10.37,
                        0.61,
                        0.09,
                        0.02,
                        0.18 if k else 0.34,
                        white,
                    )
            for row in range(12):
                y = s * (11.3 + 0.76 * row)
                z = 0.6 + 0.46 * row
                stands.box(0, y, z / 2, 40, 0.78, z, dark)
                for j in range(-30, 31):
                    if j % 10:
                        stands.box(
                            0.625 * j,
                            y,
                            z + 0.38,
                            0.52,
                            0.16,
                            0.66,
                            blue if (j + row) % 6 else paint,
                        )
                        stands.box(
                            0.625 * j, y - s * 0.20, z + 0.18, 0.52, 0.39, 0.12, floor
                        )
        surrounds.append((stands.finish(), np.array((0.0, s, 0.0))))
        wall = Batch()
        if venue == "outdoor":
            wall.box(s * 24, 0, 0.6, 0.8, 65, 1.2, hedge)
        else:
            wall.box(s * 23, 0, 4, 0.2, 23, 8, plaster if venue == "practice" else dark)
        surrounds.append((wall.finish(), np.array((s, 0.0, 0.0))))
    batch.finish()
    if venue == "outdoor":
        scene = bpy.context.scene
        scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (
            0.50,
            0.72,
            1.0,
            1.0,
        )
        data = bpy.data.lights.new("Afternoon", "SUN")
        data.energy = 3.4
        data.angle = 0.072
        data.color = (1.0, 0.81, 0.66)
        sun = link("Afternoon", data)
        sun.rotation_euler = (
            Vector((0.82, 0.53, -1.0)).to_track_quat("-Z", "Y").to_euler()
        )
        return surrounds
    for x, y, z, power, w in [
        (-8, -4, 10, 1500, 7),
        (8, -4, 10, 1850, 7),
        (0, 5, 12, 1800, 8),
        (-11, 5, 8, 1200, 5),
        (11, 5, 8, 1200, 5),
    ]:
        data = bpy.data.lights.new("Arena softbox", "AREA")
        if venue == "showcase" and y > 0:
            data.color = (0.56, 0.46, 1.0)
        data.energy = power
        data.shape = "DISK"
        data.size = w
        light = link("Arena softbox", data)
        light.location = (x, y, z)
        light.rotation_euler = Vector((0, -y, -z)).to_track_quat("-Z", "Y").to_euler()
    return surrounds
