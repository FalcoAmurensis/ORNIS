"""Hand-drawn ORNIS Atlas II terrain, plants, architecture and seasonal effects.

All paths and colour ramps below are expressed in native sprite pixels. Only the
catalogue (names, anchors, packing coordinates etc.) is shared with the old map.
Run this file directly to rebuild the two transparent plates and their index.
"""

import json
from itertools import pairwise
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

ASSETS = Path(__file__).resolve().parents[3] / "assets"
OUTPUT = ASSETS / "art-v2/world"


def ramp(colors):
    return ["#" + color for color in colors.split()]


# Deep cover, core shade, half-light, leaf, sun, and reflected glints.
LEAVES = [
    ramp("1b4b42 2e7451 4c9b56 89c54e bce565 f3fa99"),
    ramp("163c45 175953 237c58 42a95e 89ce65 d6e987"),
    ramp("673043 9c3940 d15a37 f48635 fdb646 ffe48a"),
    ramp("3b4757 536278 728797 8eacb2 b9ceca ecf2e1"),
]
EVERGREEN = [
    ramp("133c44 195b51 217e5b 44a96c 84d17b d8ed93"),
    ramp("153745 174657 16615a 208861 45af73 98db97"),
    ramp("183b43 185448 25704a 4c9952 88b24f d4d678"),
    ramp("233346 1e4854 1f6062 347e78 60aa94 91c8b1"),
]
BLOSSOM = ramp("742d51 a94469 cf5684 f28fa2 ffbfbe fff0db")
WOOD = ramp("40283a 603541 85473f b36545 d99358 f3bc72")
DEAD = ramp("453345 644751 8c5f56 b78364 e0ae81 ffd99a")
SNOW = ramp("7892b2 9db9d0 c5e1ee e4f7fb fffff4")
SHADE = "#1b364665"
INK = "#243041"
CREAM = "#fff2bf"
RED = "#f55539"


class Pen:
    """Draw with integer vertices and deliberately hard 1 px edges."""

    def __init__(self, size, season, seed):
        self.im = Image.new("RGBA", size)
        self.d = ImageDraw.Draw(self.im)
        self.s = season
        self.f = LEAVES[season]
        self.rng = Random(seed)

    def dot(self, c, *pts):
        self.d.point(pts, fill=c)

    def line(self, c, *pts, w=1):
        self.d.line(pts, fill=c, width=w)

    def poly(self, c, *pts):
        self.d.polygon(pts, fill=c)

    def rect(self, c, x1, y1, x2, y2):
        self.d.rectangle((x1, y1, x2, y2), fill=c)

    def oval(self, c, x, y, rx, ry):
        self.d.ellipse((x - rx, y - ry, x + rx, y + ry), fill=c)

    def dash(self, c, x, y, n=2):
        self.line(c, (x, y), (x + n - 1, y))

    def tuft(self, x, y, f=None, h=4):
        f = f or self.f
        self.dash(f[0], x - 2, y, 6)
        self.line(f[1], (x - 3, y - h + 1), (x - 1, y), (x + 1, y), (x + 3, y - h + 1))
        self.line(f[2], (x, y), (x, y - h))
        self.line(f[4], (x - 3, y - h), (x - 1, y - 1))
        self.dot(f[5], (x, y - h), (x + 3, y - h + 1))

    def flower(self, x, y, c=CREAM):
        self.dash(BLOSSOM[1], x - 1, y + 1, 3)
        self.dash(c, x - 1, y, 3)
        self.dot(c, (x, y - 1), (x, y + 1))
        self.dot("#ffaf38", (x, y))

    def fruit(self, x, y, ripe):
        self.oval("#863943" if ripe else "#155149", x, y, 2, 2)
        self.oval(RED if ripe else "#a2ce41", x, y - 1, 2, 1)
        self.dash("#ff9337" if ripe else "#def358", x - 1, y, 3)
        self.dot(CREAM, (x - 1, y - 1))
        self.dot(self.f[0], (x, y - 2), (x + 1, y - 3))

    def bough(self, points, w, bark=WOOD):
        """Taper a branch from its fork toward the last vertex."""
        for i, (a, b) in enumerate(pairwise(points)):
            width = max(w - i, 1)
            self.line(bark[0], a, b, w=width)
            if width > 2:
                self.line(bark[2], a, b, w=width - 2)
                self.line(bark[3], a, (b[0], b[1] - 1))
            else:
                self.dot(bark[2], b)

    def crown(self, x, y, r, f, lift=0):
        """Scalloped tufts, each with a shaded lower lip and sun on the left."""

        def lobes(c, px, py, size):
            for dx, dy, radius in (
                (-0.52, 0.13, 0.55),
                (-0.24, -0.32, 0.57),
                (0.28, -0.29, 0.46),
                (0.57, 0.09, 0.46),
                (0.12, 0.23, 0.59),
            ):
                self.oval(
                    c,
                    px + round(dx * size),
                    py + round(dy * size),
                    round(radius * size),
                    round(radius * size * 0.88),
                )

        lobes(f[0], x, y, r)
        lobes(f[1 + lift], x, y - 1, r - 1)
        lobes(f[2 + lift], x - 1, y - 2, r - 2)
        lobes(f[3 + lift], x - r // 4, y - r // 3, r // 2)
        for i in range(r + 1):
            u = self.rng.randint(1 - r, r - 1)
            v = self.rng.randint(-r // 2, r // 2)
            if u * u + v * v >= r * r:
                continue
            c = f[min(5, 4 + lift)] if u + v < -1 else f[lift + 1]
            self.dash(c, x + u - 1, y + v)
            if i % 2 == 0:
                self.dot(c, (x + u - 1, y + v + 1))
        self.dash(f[4 + lift], x - r // 2 - 1, y - r // 2, 3)
        self.dot(f[5], (x - r // 2 - 2, y - r // 2 + 1), (x + 1, y - r // 2))
        if r >= 5:
            # Interrupt the outline with a few projecting pairs of leaves.
            for u, v in (
                (x - r + 1, y + 1),
                (x + r - 2, y + 1),
                (x - r // 3, y - r + 2),
            ):
                self.dash(f[1], u, v + 1, 3)
                self.dash(f[3 + lift], u - 1, v, 3)
                self.dot(f[4 + lift], (u - 1, v - 1), (u + 2, v - 1))
            self.dash(f[1 + lift], x - 2, y + r // 2, 4)
            self.dot(f[3], (x - 2, y + r // 2), (x + 2, y + r // 2 + 1))


# Each integer path starts on the trunk or a parent branch. The skeleton is
# shared across seasons, so a canopy can shed leaves without moving its tree.
OAK = (
    ((23, 61), (25, 53), (23, 44), (24, 35), (20, 27), (22, 17), (19, 11)),
    ((24, 47), (18, 39), (10, 36), (7, 30), (5, 24)),
    ((24, 45), (27, 37), (36, 33), (38, 25), (42, 20)),
    ((18, 40), (15, 35), (15, 27), (10, 21), (11, 15)),
    ((24, 37), (30, 30), (31, 24), (29, 19), (32, 14)),
    ((20, 28), (16, 21), (16, 13), (12, 10)),
    ((21, 20), (26, 13), (25, 6)),
    ((35, 33), (42, 31), (45, 27)),
    ((38, 26), (34, 20), (36, 16)),
    ((15, 29), (19, 24), (18, 19)),
    ((7, 30), (11, 26)),
    ((31, 25), (34, 23)),
    ((27, 37), (26, 29)),
    ((10, 36), (4, 34), (2, 30)),
    ((12, 23), (6, 21)),
    ((16, 13), (20, 8)),
    ((26, 13), (30, 9)),
    ((36, 17), (40, 14)),
    ((25, 10), (22, 5)),
)
CHERRY = (
    ((20, 53), (19, 47), (25, 41), (26, 36), (21, 26), (23, 17), (19, 10)),
    ((24, 42), (19, 33), (10, 31), (7, 26), (3, 25)),
    ((26, 38), (33, 32), (35, 25), (41, 20), (43, 15)),
    ((19, 34), (14, 27), (14, 22), (10, 18), (11, 13)),
    ((24, 31), (28, 24), (29, 17), (33, 13), (33, 8)),
    ((22, 23), (17, 19), (16, 12), (12, 8)),
    ((23, 17), (26, 11), (23, 5)),
    ((32, 32), (41, 30), (45, 26)),
    ((36, 24), (35, 16), (39, 12)),
    ((14, 24), (18, 21)),
    ((8, 27), (7, 20), (4, 17)),
    ((29, 18), (25, 14)),
    ((41, 30), (40, 26)),
    ((23, 8), (19, 5)),
    ((39, 21), (44, 20)),
    ((11, 31), (4, 32)),
    ((16, 12), (20, 8)),
)
ORCHARD = (
    ((19, 45), (18, 40), (20, 33), (17, 28), (18, 19), (14, 12)),
    ((20, 35), (13, 30), (7, 29), (4, 21)),
    ((19, 34), (26, 30), (30, 23), (29, 17), (33, 11)),
    ((13, 30), (11, 23), (8, 18), (8, 13)),
    ((18, 25), (22, 19), (22, 12), (25, 6)),
    ((26, 31), (33, 30), (37, 24)),
    ((21, 19), (26, 16), (27, 10)),
    ((11, 23), (15, 18)),
    ((18, 19), (19, 10), (15, 6)),
    ((31, 24), (35, 19)),
    ((7, 29), (3, 26)),
    ((9, 20), (4, 16)),
)
# (x, y, radius, sunny side) for each individual mass of foliage.
OAK_LEAVES = (
    (9, 32, 7, 0),
    (22, 33, 7, 0),
    (38, 30, 7, 0),
    (39, 22, 7, 0),
    (29, 24, 8, 0),
    (13, 25, 8, 0),
    (7, 23, 6, 1),
    (17, 31, 6, 1),
    (32, 31, 6, 0),
    (34, 15, 8, 0),
    (14, 16, 8, 1),
    (22, 20, 8, 1),
    (24, 10, 9, 1),
    (31, 22, 5, 1),
)
CHERRY_LEAVES = (
    (8, 28, 6, 0),
    (21, 29, 7, 0),
    (36, 29, 7, 0),
    (41, 24, 5, 0),
    (37, 17, 7, 0),
    (28, 23, 7, 1),
    (13, 23, 7, 1),
    (6, 21, 5, 1),
    (13, 14, 7, 1),
    (32, 12, 6, 0),
    (22, 11, 8, 1),
    (21, 21, 6, 1),
    (32, 29, 4, 1),
)
ORCHARD_LEAVES = (
    (7, 25, 6, 0),
    (17, 24, 7, 0),
    (30, 26, 7, 0),
    (32, 18, 6, 0),
    (26, 14, 7, 0),
    (11, 15, 7, 1),
    (13, 24, 6, 1),
    (20, 10, 7, 1),
    (21, 19, 7, 1),
)
LAUREL_LEAVES = (
    (8, 28, 6, 0),
    (30, 26, 7, 0),
    (20, 29, 7, 0),
    (16, 21, 7, 0),
    (27, 17, 8, 0),
    (10, 17, 7, 0),
    (16, 11, 6, 1),
    (22, 8, 7, 1),
    (22, 19, 7, 1),
    (28, 24, 5, 0),
    (11, 25, 6, 1),
)
FRUIT = ((11, 16), (18, 22), (31, 28), (6, 26), (28, 14), (32, 19), (17, 10), (23, 14))


def tree(p, key, stage=2):
    cherry = key == "cherry_tree"
    oak = key == "broadleaf_tree"
    evergreen = key == "evergreen_tree"
    blossom = cherry and p.s == 0
    branches, leaves = {
        "cherry_tree": (CHERRY, CHERRY_LEAVES),
        "broadleaf_tree": (OAK, OAK_LEAVES),
        "fruit_tree": (ORCHARD, ORCHARD_LEAVES),
        "evergreen_tree": (ORCHARD, LAUREL_LEAVES),
    }[key]
    x, y = branches[0][0]
    bark = DEAD if p.s == 3 else WOOD
    f = EVERGREEN[p.s] if evergreen else p.f
    p.oval(SHADE, x + 1, y - 1, 13 if oak else 10, 3)
    p.poly(
        bark[0],
        (x - 8, y),
        (x - 4, y - 2),
        (x - 2, y - 7),
        (x + 2, y - 7),
        (x + 4, y - 3),
        (x + 7, y),
        (x + 1, y - 1),
        (x, y + 1),
        (x - 2, y),
    )
    widths = (8 if oak else 7, 5, 5, 4, 4, 2, 2, 2, 2)
    for i, path in enumerate(branches):
        p.bough(path, widths[i] if i < len(widths) else 1, bark)
    p.line(bark[4], (x - 6, y - 1), (x - 2, y - 3), (x - 1, y - 6))
    p.line(bark[1], (x + 1, y - 4), (x, y))
    p.dash(bark[3], x + 1, y - 2, 3)
    p.tuft(x - 6, y, f, 3)
    if oak:
        p.oval(bark[0], 25, 49, 2, 3)
        p.oval(bark[1], 25, 48, 1, 2)
        p.dash(bark[4], 24, 52, 3)

    if blossom and stage == 0:
        for path in branches:
            u, v = path[-1]
            p.dot(BLOSSOM[2], (u, v), (u + 1, v - 1))
            p.dash(BLOSSOM[4], u - 1, v - 1)
    elif p.s != 3 or evergreen:
        for i, (u, v, r, light) in enumerate(leaves):
            colors = f
            if blossom and not (stage == 3 and i % 3 == 0):
                colors = BLOSSOM
            if blossom and stage == 1:
                r = max(3, r - 3)
            if blossom and stage == 3:
                r = max(4, r - 2)
            p.crown(u, v, r, colors, light)
            if colors is BLOSSOM:
                p.flower(u - 1, v - 1, "#fff9ed")
                p.dash(BLOSSOM[5], u + 3, v + 2)
        if blossom and stage == 3:
            for u, v in (
                (5, 36),
                (11, 40),
                (39, 35),
                (37, 43),
                (30, 51),
                (42, 38),
                (24, 49),
            ):
                p.dash(BLOSSOM[4], u, v)
                p.dot(BLOSSOM[2], (u, v + 1))
    if evergreen and p.s == 3:
        for u, v in FRUIT[::2]:
            p.flower(u, v, RED)
    if key == "fruit_tree":
        for i, (u, v) in enumerate(FRUIT):
            if p.s == 0:
                p.flower(u, v, "#fffbe7")
            elif (p.s == 1 and i % 2 == 0) or p.s == 2:
                p.fruit(u, v, p.s == 2)
        if p.s == 3:
            p.fruit(8, 24, True)
            p.fruit(31, 26, True)
    if p.s == 3:
        p.dash(SNOW[3], x + 2, y - 1, 5)
        if not evergreen:
            for path in branches[1:8]:
                for (u1, v1), (u2, v2) in pairwise(path):
                    if abs(v1 - v2) < abs(u1 - u2):
                        p.line(SNOW[3], (u1, v1 - 2), (u2, v2 - 2))


def conifer(p):
    f = EVERGREEN[p.s]
    p.oval(SHADE, 21, 52, 10, 2)
    p.rect(WOOD[0], 17, 33, 22, 53)
    p.rect(WOOD[2], 18, 35, 20, 53)
    p.line(WOOD[4], (18, 48), (18, 52), (15, 53))
    p.tuft(24, 53)
    x = 20

    def layer(c, dx, dy, y, w, h):
        p.poly(
            c,
            (x + dx, y - h + dy),
            (x + dx + w // 2, y - h // 3 + dy),
            (x + dx + w, y + dy),
            (x + dx + w // 2, y - 2 + dy),
            (x + dx + w // 2 + 1, y + 2 + dy),
            (x + dx + 2, y + dy),
            (x + dx, y + 3 + dy),
            (x + dx - 4, y + dy),
            (x + dx - w // 2 - 2, y + 2 + dy),
            (x + dx - w // 2, y - 1 + dy),
            (x + dx - w, y + dy),
            (x + dx - w // 2, y - h // 3 + dy),
        )

    for y, w, h in (
        (44, 18, 20),
        (36, 15, 18),
        (29, 13, 16),
        (21, 10, 13),
        (14, 6, 12),
    ):
        layer(f[0], 0, 1, y, w, h)
        layer(f[1], 0, 0, y, w, h)
        layer(f[2], -1, -1, y, w, h)
        for side in (1, -1):
            for j in range(1, w, 4):
                u = x + side * j
                v = y - 1 + (j % 3)
                c = f[3] if side > 0 else f[4]
                p.poly(f[1], (x, y - h + 4), (u, v - 5), (u + side * 2, v - 1))
                p.line(c, (x, y - h + 3), (u, v - 6), (u + side * 2, v - 4), w=2)
                p.dot(f[5], (u, v - 5), (u - side, v - 7))
                if p.s == 3:
                    p.line(
                        SNOW[2],
                        (u - side * 3, v - 8),
                        (u, v - 5),
                        (u + side, v - 5),
                        w=2,
                    )
                    p.dash(SNOW[4], u - 1, v - 6, 3)
        p.dash(f[4], x - 2, y - h + 3, 3)
        p.dot(f[5], (x - 1, y - h + 1))


# The map repeats these textures at full density. Most of each terrain ramp
# sits within a narrow range; accents are reserved for objects and open water.
FLOORS = {
    "short_grass": (
        "b1d77d a6ce71 9ec86d c5e784",
        "83be76 78b36d 67a665 9fd37c",
        "d8b468 d1aa61 c49d56 edc376",
        "aabfc0 9cb5b9 8ea7ae c9d7ce",
    ),
    "leaf_litter": (
        "88b46b 7da962 74a059 a8c66b",
        "57976c 508d61 47865d 74a86b",
        "bd7950 b37049 a76147 df9553",
        "81989f 788f95 718690 a2b2ac",
    ),
    "needle_floor": (
        "77a06c 709668 648762 9db379",
        "4b8969 447d61 3b765d 679d6b",
        "a58459 997e57 906e4c bd975f",
        "78939a 708991 667e8b 94aaaa",
    ),
    "bare_soil": (
        "deaf73 d8a570 c89861 edc687",
        "c3935c b98856 a97950 d7a566",
        "d39a59 ca8e53 b97e49 e9af69",
        "b99c83 ad907d a38876 d8bda7",
    ),
    "paddy": (
        "91cdb6 82bfa6 5a9f7b b7de88",
        "a4c75d 97b952 72a351 d5e66a",
        "ebbe53 d9af50 bb8e3f ffd879",
        "b3a586 a49580 937e70 d3be94",
    ),
    "stone_paving": (
        "c3b59b b8ab93 a79887 d5caaf",
        "a6a698 9da092 8d8e87 bec2ab",
        "c0a084 b99a82 a58a75 d9b995",
        "b8b5ad aeaba7 9b989b d2d0c5",
    ),
    "gravel_bar": (
        "c7bf97 beb590 a7a68b ddd5b1",
        "acb396 9ba88f 839987 c6cba9",
        "c8ae89 bfa682 ac957c e1c19c",
        "aeb6b1 a3afa8 939fa3 c8d4c7",
    ),
    "wet_mud": (
        "a99d70 a0946d 938565 bbae7b",
        "888660 7f7c5c 707258 9e9b72",
        "aa865f a17e5b 917254 bf976c",
        "8f8982 847e78 787570 a59b90",
    ),
    "shallow_water": (
        "74d5c4 6bcdbe 5ac7b9 a0e8cc",
        "51c3ba 46b9b1 38b2ae 85decc",
        "66b7ae 5ab0a6 50a59c 8accb8",
        "88bfca 7eb6bf 72acbd b9dce1",
    ),
    "open_water": (
        "3ca9b5 36a2b1 2c9da9 65c7c9",
        "248fa4 20889c 1c7f97 46b2bc",
        "3a929a 368b95 2e828e 69b6ad",
        "598fa9 528aa4 48819e 82aec6",
    ),
}


def floor(p, key):
    base, soft, shadow, shine = ramp(FLOORS[key][p.s])
    p.rect(base, 0, 0, 15, 15)
    p.dash(soft, 2, 2, 4)
    p.dash(soft, 4, 3, 5)
    p.dash(soft, 10, 12, 3)
    if key == "short_grass":
        p.line(soft, (2, 9), (3, 10), (4, 10), (5, 8))
        p.dot(shine, (2, 8), (5, 7), (11, 4))
        p.dash(shadow, 3, 11, 2)
    elif key == "leaf_litter":
        p.poly(soft, (1, 11), (3, 7), (6, 7), (4, 10))
        p.line(shine, (1, 10), (3, 8), (5, 8))
        p.dash(shadow, 3, 11, 2)
        p.dash(soft, 11, 6, 3)
        p.dot(shine, (10, 5), (11, 12))
    elif key == "needle_floor":
        p.line(shadow, (3, 10), (5, 7))
        p.line(shine, (3, 7), (6, 9))
        p.line(soft, (10, 4), (13, 2))
        p.dot(shine, (11, 5), (10, 10))
    elif key == "paddy":
        for x, y in ((2, 2), (10, 2), (6, 10), (14, 10)):
            p.dash(soft, x - 2, y + 2, 4)
            p.line(shadow, (x - 1, y), (x, y + 1), (x + 1, y - 1))
            p.dot(shine, (x - 2, y - 1), (x + 1, y - 1))
            if p.s in (1, 2):
                p.line(shine, (x - 1, y - 2), (x, y))
    elif key == "stone_paving":
        for y, x in ((0, 3), (5, 12), (10, 6)):
            p.dash(shadow, 0, y, 16)
            p.dash(shine, x + 1, y + 1, 4)
            p.line(shadow, (x, y), (x, y + 4))
            p.dash(soft, x - 2, y + 4, 2)
    elif key == "gravel_bar":
        for x, y, r in ((4, 6, 2), (12, 9, 1), (13, 2, 1), (6, 13, 1), (1, 11, 1)):
            p.oval(soft, x, y, r, 1)
            p.dash(shadow, x - r + 1, y + 1, r + 1)
            p.dash(shine, x - r, y - 1, r + 1)
    elif key in ("bare_soil", "wet_mud"):
        p.dash(soft, 1, 11, 5)
        p.dash(shine, 1, 10, 3)
        p.dash(soft, 10, 6, 4)
        p.dot(shadow, (11, 5), (8, 12), (6, 4))
        if key == "wet_mud":
            p.dash(shadow, 2, 8, 6)
            p.dash(shine, 3, 9, 3)
    else:
        p.dash(soft, 6, 10, 4)
        p.dash(shine, 1, 6, 3)
        p.dash(shadow, 3, 7, 5)
        p.dot(shine, (5, 5), (10, 11))


def border(p, key):
    if key == "cut_bank":
        p.poly(WOOD[0], (1, 14), (3, 8), (18, 6), (29, 9), (31, 19), (19, 22), (2, 20))
        p.poly(WOOD[2], (2, 13), (4, 9), (19, 7), (28, 10), (29, 18), (19, 21), (3, 19))
        p.poly(
            WOOD[3], (3, 11), (10, 12), (17, 11), (14, 16), (16, 19), (11, 18), (3, 19)
        )
        p.line(WOOD[4], (3, 15), (8, 15), (12, 14), (17, 15), (21, 15))
        p.dash(WOOD[1], 16, 17, 6)
        p.line(WOOD[1], (29, 14), (26, 14), (25, 18))
        p.oval(WOOD[0], 20, 13, 3, 2)
        p.dash(WOOD[4], 18, 16, 4)
        p.poly(
            p.f[0],
            (1, 10),
            (5, 5),
            (26, 6),
            (30, 10),
            (22, 10),
            (16, 12),
            (12, 10),
            (6, 12),
        )
        p.poly(p.f[3], (1, 9), (5, 5), (26, 6), (29, 8), (18, 9), (12, 8), (6, 10))
        for x in (6, 17, 25):
            p.tuft(x, 7, h=4)
        p.dash(p.f[5], 10, 7, 3)
        return
    if key == "paddy_bund":
        p.rect(WOOD[2], 0, 11, 15, 15)
        p.rect(WOOD[4], 0, 10, 15, 12)
        p.dash(WOOD[1], 2, 14, 5)
        p.dash(WOOD[5], 8, 10, 5)
        p.tuft(4, 11, h=3)
        return
    puddle = key == "water_edge"
    f = p.f
    if puddle:
        p.dash("#ceebc6", 0, 15, 9)
        p.dash("#80cebf", 7, 14, 9)
    else:
        p.dash(f[2], 0, 15, 16)
    for x, y in ((2, 14), (5, 13), (12, 14)):
        p.tuft(x, y, h=4 if x == 5 else 3)
    p.dash(f[4], 8, 14, 3)
    p.dash(f[1], 14, 13, 2)


def timber(p, key):
    f = p.f
    if key in ("hollow_trunk", "snag"):
        hollow = key == "hollow_trunk"
        bark = WOOD if hollow else DEAD
        p.oval(SHADE, 12, 37, 10, 2)
        p.bough(((11, 28), (6, 21), (5, 15), (2, 12)), 4, bark)
        p.bough(((12, 21), (17, 17), (21, 10)), 4, bark)
        if hollow:
            p.poly(
                bark[0],
                (2, 37),
                (7, 32),
                (8, 10),
                (10, 6),
                (12, 9),
                (16, 7),
                (15, 29),
                (20, 37),
            )
            p.poly(bark[2], (5, 36), (8, 31), (9, 11), (14, 9), (13, 29), (17, 36))
            p.oval(bark[4], 11, 19, 4, 6)
            p.oval(bark[0], 12, 19, 4, 5)
            p.oval(INK, 12, 19, 3, 4)
            p.dash(bark[3], 9, 25, 4)
            p.line(bark[4], (11, 27), (10, 32), (7, 35))
            if p.s != 3:
                p.crown(9, 9, 4, f)
                p.crown(18, 12, 3, f)
        else:
            p.bough(((11, 37), (12, 28), (10, 18), (14, 9), (13, 2)), 7, bark)
            p.bough(((13, 11), (17, 9), (18, 5)), 3, bark)
            p.bough(((6, 20), (6, 10), (8, 6)), 2, bark)
            p.line(bark[5], (9, 33), (10, 26), (9, 19), (11, 13), (13, 9), (13, 3))
            p.dash(bark[0], 10, 22, 3)
            p.dot(bark[4], (9, 23), (10, 24))
        p.tuft(6, 37)
        p.tuft(17, 37, h=3)
    elif key == "fallen_log":
        p.oval(SHADE, 16, 13, 14, 2)
        p.bough(((22, 8), (23, 3), (27, 1)), 3)
        p.poly(WOOD[0], (4, 4), (25, 4), (30, 2), (28, 7), (31, 11), (20, 13), (6, 14))
        p.poly(WOOD[2], (6, 5), (27, 5), (26, 9), (28, 11), (6, 12))
        p.dash(WOOD[1], 10, 10, 12)
        p.dash(WOOD[3], 14, 6, 11)
        p.oval(WOOD[0], 6, 9, 5, 5)
        p.oval(WOOD[5], 6, 9, 4, 4)
        p.oval(WOOD[2], 6, 9, 3, 3)
        p.oval(WOOD[4], 6, 9, 2, 2)
        p.dot(WOOD[1], (6, 9), (7, 8))
        p.crown(13, 5, 4, f)
        p.tuft(19, 6, f)
        p.tuft(25, 13, f, h=3)
    else:
        if key == "high_perch":
            paths = (
                ((5, 23), (6, 18), (12, 13), (23, 11), (29, 5)),
                ((13, 13), (14, 9), (12, 4)),
                ((21, 11), (22, 7), (20, 3)),
            )
        elif key == "overwater_perch":
            paths = (
                ((0, 12), (10, 8), (22, 9), (31, 5)),
                ((6, 10), (6, 5), (2, 2)),
                ((18, 9), (22, 5), (21, 2)),
            )
        else:
            paths = (
                ((1, 12), (11, 8), (17, 8), (22, 4)),
                ((9, 9), (10, 4), (7, 2)),
                ((13, 8), (16, 11), (22, 11)),
            )
        for i, path in enumerate(paths):
            p.bough(path, 4 if i == 0 and key != "twig_branch" else 2)
        for path in paths[1:]:
            x, y = path[-1]
            if p.s == 3:
                p.dash(SNOW[3], x, y, 3)
            else:
                p.oval(f[1], x, y, 2, 1)
                p.dash(f[4], x - 2, y - 1, 3)


def herbs(p, key):
    f = p.f if p.s != 3 else DEAD
    if key in ("tall_grass", "reed_clump"):
        reed = key == "reed_clump"
        x, y = (11, 29) if reed else (8, 22)
        p.oval(SHADE, x, y, 7, 1)
        if p.s == 3:
            f = DEAD
        heads = (
            ((3, 9), (9, 4), (15, 7), (21, 4)) if reed else ((2, 6), (8, 3), (13, 9))
        )
        for u, v in heads:
            if p.s in (0, 3):
                v += 5
            p.line(f[1], (x, y), (u, v))
            p.d.line(((u, v), (u - 1, v + 5)), fill=WOOD[2] if reed else f[4], width=2)
            p.line(CREAM, (u, v), (u - 1, v + 3))
        for dx, dy in ((-7, 11), (-5, 8), (-1, 14), (4, 9), (7, 6), (3, 4), (-5, 4)):
            if p.s == 3:
                dy = dy // 2
            u = x + dx
            p.line(f[1], (x, y), (u, y - dy + 2), (u, y - dy))
            p.line(f[3], (x, y - 1), (u, y - dy))
            p.dot(f[5], (u, y - dy))
        p.tuft(x - 3, y, f)
        p.tuft(x + 4, y, f, 3)
    elif key == "aquatic_plants":
        p.dash("#a5eadd", 0, 11, 7)
        p.dash("#c9eee2", 9, 7, 7)
        if p.s == 3:
            p.line(DEAD[2], (4, 10), (4, 7), (2, 5))
            return
        for x, y in ((4, 9), (11, 5), (12, 12)):
            p.oval(f[0], x, y, 3, 2)
            p.oval(f[3], x, y - 1, 3, 1)
            p.dash(f[5], x - 2, y - 2, 3)
            p.dash(f[2], x + 1, y - 1, 2)
        if p.s == 1:
            p.flower(4, 7, BLOSSOM[4])
    elif key == "dense_scrub":
        p.oval(SHADE, 12, 13, 10, 2)
        for x, y, r in ((6, 10, 5), (17, 10, 5), (11, 7, 6), (14, 11, 4)):
            p.bough(((11, 14), (x, y), (x - 2, y - 5)), 2)
            p.crown(x, y, r - 2 if p.s == 3 else r, EVERGREEN[3] if p.s == 3 else f)
        if p.s == 0:
            p.flower(9, 6)
            p.flower(17, 9)
        if p.s in (2, 3):
            p.dot(RED, (10, 8), (12, 7), (15, 11), (4, 9), (17, 7))
    elif key == "thorn_scrub":
        p.oval(SHADE, 12, 21, 10, 2)
        for i, (u, v) in enumerate(
            ((3, 13), (6, 7), (10, 5), (16, 8), (20, 5), (21, 15))
        ):
            p.bough(((11, 21), (u, 15), (u - 1, v), (u + 1, v - 3)), 2)
            p.line(WOOD[0], (u, 14), (u - 3, 12))
            if p.s < 3:
                p.crown(u, v + 1, 3 if p.s != 1 else 4, f)
                p.dot(RED, (u + 1, v + 2))
            if i % 2:
                p.dash(f[4], u - 2, v - 1)
        p.tuft(9, 21, f)
    elif key == "fern_patch":
        p.oval(SHADE, 8, 14, 7, 1)
        for u, v in ((1, 8), (4, 5), (9, 2), (14, 6), (14, 11)):
            dy = 13 - v
            for i in range(dy):
                x = round(u + (7 - u) * (i / dy) ** 2)
                y = v + i
                p.dash(f[1], x - 1, y, 3 if i % 2 == 0 else 2)
                p.dot(f[4] if i % 2 == 0 else f[2], (x - 1, y))
            p.dash(f[5], u, v)
        if p.s == 0:
            p.oval(f[4], 10, 4, 2, 2)
            p.oval(f[2], 10, 4, 1, 1)
    elif key == "crevice_rock":
        slate = ramp("343a4f 4f5764 6c7a7d 8e9c99 bcc4af ecdfb4")
        p.oval(SHADE, 11, 13, 11, 2)
        p.poly(
            slate[0],
            (0, 13),
            (2, 8),
            (8, 3),
            (16, 3),
            (22, 9),
            (23, 12),
            (17, 14),
            (6, 14),
        )
        p.poly(slate[1], (1, 12), (7, 6), (17, 5), (22, 11), (16, 13), (8, 13))
        p.poly(slate[2], (1, 12), (4, 7), (12, 5), (8, 11))
        p.poly(slate[4], (3, 8), (8, 4), (16, 4), (12, 7), (8, 8))
        p.poly(slate[3], (14, 7), (17, 5), (21, 10), (15, 9))
        p.line(slate[0], (14, 4), (10, 8), (12, 9), (9, 14))
        p.dash(slate[5], 6, 6, 3)
        p.dash(f[2], 15, 6, 3)
        p.tuft(18, 13, f, 3)
        p.dash(f[4], 3, 8, 4)
        if p.s == 3:
            p.dash(SNOW[3], 7, 3, 8)
            p.dash(SNOW[4], 5, 4, 7)


def village(p, key):
    f = p.f
    stone = ramp("333147 53465c 7b6671 a8847b d8af8a f2d5a1")
    roof = ramp("24263c 30354f 405273 607e9a 9ebaba ecd8bc")
    if key == "eaves":
        # Plaster, timber framing and rice-paper lattice beneath an upswept
        # giwa roof. Keep the lower-right eave free for a swallow's mud nest.
        p.oval(SHADE, 23, 29, 20, 2)
        p.rect(WOOD[0], 6, 13, 41, 29)
        p.rect("#f0c48c", 8, 17, 39, 27)
        p.rect("#c58869", 9, 18, 38, 20)
        p.rect(WOOD[1], 14, 18, 29, 28)
        p.rect("#ffce69", 15, 20, 28, 27)
        p.dash(CREAM, 16, 21, 12)
        for x in (17, 19, 22, 25, 27):
            p.line(WOOD[2], (x, 20), (x, 27), w=2 if x == 22 else 1)
        p.dash(WOOD[2], 15, 24, 14)
        for x in (7, 36):
            p.rect(WOOD[0], x, 17, x + 3, 29)
            p.rect(WOOD[2], x + 1, 18, x + 2, 28)
            p.line(WOOD[4], (x + 1, 19), (x + 1, 26))
            p.rect(stone[3], x - 1, 28, x + 4, 29)
        p.rect(WOOD[1], 4, 13, 43, 18)
        p.dash(WOOD[3], 5, 17, 37)
        for x in range(5, 44, 5):
            p.rect(WOOD[0], x, 14, x + 2, 18)
            p.rect(WOOD[4], x, 16, x + 1, 17)
        p.poly(
            roof[0],
            (0, 9),
            (7, 6),
            (9, 2),
            (38, 2),
            (41, 6),
            (47, 9),
            (44, 15),
            (38, 16),
            (9, 16),
            (3, 15),
        )
        p.poly(roof[2], (2, 10), (10, 4), (37, 4), (45, 10), (41, 13), (7, 13))
        for i in range(11):
            x = 4 + i * 4
            y = 13 - (2 if i in (0, 10) else 1 if i in (1, 9) else 0)
            dx = 10 + round(i * 2.7)
            p.line(roof[0], (x + 1, y), (dx + 1, 4))
            p.line(roof[3], (x - 1, y), (dx - 1, 4))
            p.oval(roof[0], x, y, 2, 2)
            p.oval(roof[2], x, y, 1, 1)
            p.dash(roof[4], x - 1, y - 1)
        p.dash(roof[0], 8, 3, 32)
        p.dash(roof[4] if p.s != 3 else SNOW[4], 8, 2, 32)
        for x in (7, 40):
            p.rect(roof[0], x - 1, 0, x + 1, 3)
            p.dash(roof[4], x - 1, 0, 2)
        if p.s == 3:
            p.line(SNOW[2], (1, 9), (12, 11), (36, 11), (46, 9), w=2)
            p.dash(SNOW[4], 7, 9, 15)
            p.dash(SNOW[4], 26, 10, 12)
        else:
            p.oval("#852738", 7, 20, 2, 3)
            p.oval(RED, 7, 19, 2, 2)
            p.dash(CREAM, 6, 18, 2)
            p.dot(WOOD[5], (7, 24))
        p.tuft(39, 29, h=4)
        p.tuft(4, 29, h=3)
    elif key == "building_ledge":
        p.oval(SHADE, 16, 29, 14, 2)
        p.rect(stone[0], 4, 6, 27, 29)
        for j in range(5):
            for i in range(3):
                u = 5 + 8 * i
                v = 9 + j * 4
                p.rect(stone[2 + (i + j) % 2], u, v, u + 6, v + 2)
                p.dash(stone[4], u, v, 5)
        p.rect(stone[0], 1, 4, 30, 11)
        p.rect(stone[4], 2, 5, 29, 9)
        p.dash(stone[5], 2, 5, 28)
        p.dash(stone[2], 2, 9, 28)
        p.dash(stone[3], 6, 6, 2)
        p.dash(stone[3], 17, 7, 5)
        p.rect(stone[0], 11, 16, 20, 26)
        p.oval(stone[0], 16, 17, 5, 4)
        p.oval("#ffc975", 16, 17, 3, 2)
        p.rect("#ffc975", 13, 17, 18, 25)
        p.line(stone[1], (16, 15), (16, 25))
        p.dash(stone[1], 12, 20, 8)
        p.rect(stone[4], 8, 26, 23, 27)
        p.tuft(5, 29)
        if p.s == 3:
            p.dash(SNOW[4], 2, 4, 28)
            p.dash(SNOW[3], 5, 5, 12)
        else:
            for x, y in ((26, 5), (28, 9), (25, 12), (27, 14)):
                p.crown(x, y, 3, f)
    elif key == "fence_post":
        p.oval(SHADE, 8, 22, 7, 1)
        for y in (7, 14):
            p.rect(WOOD[0], 0, y, 15, y + 4)
            p.rect(WOOD[3], 0, y + 1, 15, y + 2)
            p.dash(WOOD[4] if p.s != 3 else SNOW[3], 0, y, 16)
        for x in (2, 10):
            p.poly(WOOD[0], (x, 21), (x, 5), (x + 2, 2), (x + 4, 5), (x + 4, 21))
            p.rect(WOOD[2], x + 1, 6, x + 3, 20)
            p.line(WOOD[4], (x + 1, 5), (x + 1, 19))
            p.dot(INK, (x + 2, 9), (x + 2, 16))
            p.dot(WOOD[5] if p.s != 3 else SNOW[4], (x + 2, 3), (x + 1, 4))
        p.tuft(7, 22)
    elif key == "utility_wire":
        p.oval(SHADE, 12, 45, 7, 2)
        p.rect(WOOD[0], 10, 2, 14, 45)
        p.rect(WOOD[2], 11, 3, 13, 44)
        p.line(WOOD[4], (11, 3), (11, 44))
        p.rect(WOOD[0], 2, 9, 22, 12)
        p.dash(WOOD[3], 3, 10, 19)
        p.line(WOOD[1], (5, 12), (12, 18), (19, 12))
        for x in (4, 19):
            p.rect(INK, x - 1, 4, x + 1, 9)
            for y in (4, 7):
                p.dash(roof[4], x - 1, y, 3)
                p.dot(CREAM, (x - 1, y))
        p.line(INK, (0, 6), (4, 5), (10, 6), (17, 6), (19, 5), (23, 6))
        p.rect(roof[0], 9, 26, 15, 32)
        p.rect(roof[3], 10, 27, 14, 31)
        p.dash(CREAM, 10, 27, 4)
        for y in (22, 35, 37):
            p.dash(roof[0], 9, y, 7)
        p.tuft(15, 45)
        if p.s == 3:
            p.dash(SNOW[3], 3, 9, 19)
            p.dash(SNOW[4], 10, 1, 5)


def details(p, key):
    bark = DEAD if p.s == 3 else WOOD
    if key == "mast":
        p.oval(bark[0], 3, 4, 3, 3)
        p.oval((bark[3], "#abc456", bark[4], bark[3])[p.s], 3, 4, 2, 2)
        p.rect(bark[1], 0, 2, 6, 3)
        p.dot(bark[4], (4, 0), (3, 1), (1, 2), (3, 2), (5, 2))
        p.dot(CREAM, (2, 4))
    elif key == "cone":
        p.oval(bark[0], 3, 4, 3, 3)
        for x, y in ((3, 1), (1, 3), (5, 3), (3, 5)):
            p.dash(bark[3], x - 1, y, 3)
            p.dot(bark[5], (x - 1, y), (x, y + 1))
        p.dot(p.f[3], (5, 0), (6, 1), (7, 1))
    elif key == "blossom":
        p.bough(((1, 14), (6, 9), (10, 6), (14, 2)), 2)
        for x, y in ((5, 10), (10, 6), (13, 3)):
            p.oval(EVERGREEN[p.s][2], x - 2, y - 2, 2, 1)
            p.oval(BLOSSOM[1], x, y, 2, 2)
            p.flower(x, y, "#fff0dc" if p.s != 3 else RED)
    elif key == "ant_patch":
        p.oval(bark[2], 6, 5, 5, 2)
        p.oval(bark[4], 6, 4, 4, 2)
        p.oval(bark[0], 6, 4, 2, 1)
        ants = ((4, 1), (11, 4), (14, 6))
        for x, y in ants[: (2, 3, 1, 0)[p.s]]:
            p.dash(INK, x, y)
    elif key == "mud_nest":
        p.poly(bark[0], (0, 0), (15, 0), (13, 5), (10, 7), (5, 7), (2, 5))
        p.oval(bark[3], 7, 3, 6, 3)
        p.oval(bark[0], 7, 1, 5, 1)
        p.dash(bark[4], 3, 3, 8)
        p.dash(bark[1], 7, 5, 6)
        p.dot(bark[5], (2, 1), (5, 4), (3, 3), (9, 4), (11, 3))
        if p.s == 0:
            p.line(bark[5], (1, 0), (3, 2), (5, 2))
        if p.s == 1:
            p.dash(CREAM, 5, 1)
            p.dash(CREAM, 8, 1)
    else:
        hanging = key == "hanging_nest"
        x, y = (8, 9) if hanging else (12, 9)
        w = 5 if hanging else 9
        if hanging:
            p.line(bark[1], (0, 0), (3, 8), (13, 8), (15, 0))
            p.line(bark[4], (1, 0), (6, 7), (10, 7), (14, 0))
        p.oval(bark[0], x, y, w, 5)
        p.oval(bark[3], x, y, w - 1, 4)
        p.oval(bark[0], x, y - 2, w - 2, 2)
        if p.s == 0:
            p.line(bark[5], (x - w, 4), (x, 6), (x + w - 1, 3))
        if p.s == 1:
            for u in (x - 2, x + 1):
                p.oval("#a3e3cf", u, 6, 1, 2)
                p.dot(CREAM, (u, 5))
        for i in range(3):
            u = x - w - 1 + i
            v = y - 2 + i * 2
            p.line(bark[2], (u, v), (x, v + 3), (x + w + 1 - i, v - 1))
            p.line(bark[5], (u, v - 1), (x, v + 2), (x + w - i, v - 2))
        if not hanging:
            p.line(bark[1], (1, 8), (6, 11), (16, 12), (23, 6))
            p.line(bark[4], (1, 5), (7, 9), (20, 11), (23, 9))


def effects(p, key):
    if key in ("floating_petals", "fallen_leaves", "floating_leaves"):
        petals = key == "floating_petals"
        colors = BLOSSOM if petals else LEAVES[2] if p.s == 2 else DEAD
        points = ((2, 6), (11, 3), (8, 12), (13, 9), (5, 10))
        for i, (x, y) in enumerate(points[: 5 if petals else (3, 0, 5, 2)[p.s]]):
            p.dash(colors[2], x, y + 1, 2)
            p.dash(colors[4 + i % 2], x - 1, y, 3)
            if not petals:
                p.dash(colors[3], x, y - 1, 2)
            if key != "fallen_leaves":
                p.dash("#e2ffef", x - 2, y + 2, 2)
    elif key == "ground_snow":
        drifts = ((4, 8, 4), (10, 6, 4), (8, 10, 4), (13, 12, 2))
        for x, y, r in drifts[: (2, 0, 3, 4)[p.s]]:
            p.oval(SNOW[1], x, y + 1, r, r // 2)
            p.oval(SNOW[2], x, y, r, r // 2)
            p.dash(SNOW[4], x - r + 1, y - 1, r)
        p.dot(SNOW[4], (2, 3), (5, 5), (11, 14), (13, 9))
    elif key == "object_snow":
        # The terrain renderer wraps the non-empty bounds of this swatch onto
        # upward-facing pixels only. A compact lip gives the cover continuity.
        height = (3, 0, 4, 5)[p.s]
        for x in range(1, 47):
            d = (x // 6 + x // 11) % 3
            p.line(SNOW[2], (x, 25 + d), (x, 25 + height + d))
            p.line(SNOW[3], (x, 26 + d), (x, 24 + height + d))
            p.dash(SNOW[4], x, 25 + d, 1)
            p.dot(SNOW[1], (x, 26 + height + d))
    elif key == "shore_ice":
        p.poly(
            "#d6f4f495" if p.s == 3 else "#d6f4f457",
            (0, 4),
            (7, 5),
            (10, 3),
            (15, 4),
            (15, 10),
            (11, 9),
            (6, 12),
            (0, 11),
        )
        p.line(SNOW[3], (0, 4), (7, 5), (10, 3), (15, 4))
        p.line(SNOW[1], (0, 11), (6, 12), (11, 9), (15, 10))
        p.line(SNOW[4], (4, 5), (8, 8), (12, 8))


def sprite(key, meta, season, stage=2):
    p = Pen(meta["size"], season, key)
    if key in FLOORS:
        floor(p, key)
    elif key in {"wood_edge", "water_edge", "paddy_bund", "cut_bank"}:
        border(p, key)
    elif key == "conifer_tree":
        conifer(p)
    elif key in {"broadleaf_tree", "cherry_tree", "fruit_tree", "evergreen_tree"}:
        tree(p, key, stage)
    elif key in {
        "hollow_trunk",
        "snag",
        "fallen_log",
        "twig_branch",
        "high_perch",
        "overwater_perch",
    }:
        timber(p, key)
    elif key in {
        "dense_scrub",
        "tall_grass",
        "reed_clump",
        "aquatic_plants",
        "thorn_scrub",
        "fern_patch",
        "crevice_rock",
    }:
        herbs(p, key)
    elif key in {"eaves", "building_ledge", "fence_post", "utility_wire"}:
        village(p, key)
    elif key in {
        "mast",
        "cone",
        "blossom",
        "ant_patch",
        "mud_nest",
        "stick_nest",
        "hanging_nest",
    }:
        details(p, key)
    elif key in {
        "floating_petals",
        "fallen_leaves",
        "floating_leaves",
        "ground_snow",
        "object_snow",
        "shore_ice",
    }:
        effects(p, key)
    else:
        raise ValueError(f"Missing drawing for {key}")
    return p.im


def build():
    data = json.loads((ASSETS / "world/manifest.json").read_text(encoding="utf-8"))
    data["art_source"] = (
        "ORNIS Atlas II | original pixel drawings in Atlas/tools/ornis/art_v2/world.py"
    )
    atlas = Image.new("RGBA", data["atlasSize"])
    for key, meta in data["assets"].items():
        for field in ("sheet", "source", "sourceSha256", "recipeSha256"):
            meta.pop(field, None)
        for n, season in enumerate(data["seasons"]):
            if meta["visibility"][season] == "hidden":
                meta["bounds"][season] = None
                continue
            x, y, w, h = meta["frames"][season]
            art = sprite(key, meta, n)
            bounds = art.getchannel("A").getbbox()
            if art.size != (w, h) or not bounds:
                raise ValueError(f"{key} / {season} has missing or invalid art")
            meta["bounds"][season] = list(bounds)
            atlas.paste(art, (x, y))
    stages = Image.new("RGBA", (96, 112))
    for n in range(4):
        art = sprite("cherry_tree", data["assets"]["cherry_tree"], 0, n)
        stages.paste(art, (n % 2 * 48, n // 2 * 56))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    atlas.save(OUTPUT / "atlas.png")
    stages.save(OUTPUT / "cherry-bloom.png")
    (OUTPUT / "manifest.json").write_bytes(
        (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    )
    return data


if __name__ == "__main__":
    build()
