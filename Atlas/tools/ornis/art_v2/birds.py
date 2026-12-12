"""Original, native-pixel bird illustrations for ORNIS Atlas.

Run this file from any directory. Only metadata from the first edition is read.
No source bitmaps, font, model, network service or random seed are required.
Head angle, feet, tail and flight feathers have independent poses. All drawing
happens directly at the final pixel size so a 48 px pose retains its own details.
"""

import json
import math
from functools import cache
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw

if __package__:
    from .birds_plumage import (
        BLACK,
        BLUE,
        CHESTNUT,
        FEATHERS,
        INK,
        LEMON,
        MILK,
        PEACH,
        PINE,
        RED,
        WHITE,
    )
else:
    from birds_plumage import (
        BLACK,
        BLUE,
        CHESTNUT,
        FEATHERS,
        INK,
        LEMON,
        MILK,
        PEACH,
        PINE,
        RED,
        WHITE,
    )


ASSETS = Path(__file__).resolve().parents[3] / "assets"
OUTPUT = ASSETS / "art-v2/birds/atlas/birds.png"
SUN = "fff2b6"
EYE = "19162a"
GOLD = "ffaf40"


@cache
def rgb(c):
    return bytes.fromhex(c)


@cache
def mix(a, b, part):
    return bytes(round(x + (y - x) * part) for x, y in zip(rgb(a), rgb(b))).hex()


def shade(c, part=0.31):
    return mix(c, INK, part)


def light(c, part=0.34):
    return mix(c, SUN, part)


class Brush:
    """Coordinates relative to one joint. Each stroke is snapped to the grid."""

    def __init__(self, image, x, y, sx, sy=None, angle=0, flip=False):
        self.pen = ImageDraw.Draw(image)
        self.x, self.y = x, y
        self.sx, self.sy = -sx if flip else sx, sy or sx
        self.cos = math.cos(math.radians(angle))
        self.sin = math.sin(math.radians(angle))
        self.large = sx > 0.75

    def at(self, x, y):
        u, v = self.sx * x, self.sy * y
        return round(self.x + u * self.cos - v * self.sin), round(
            self.y + u * self.sin + v * self.cos
        )

    def poly(self, color, *points):
        self.pen.polygon([self.at(*p) for p in points], "#" + color)

    def line(self, color, *points, width=1):
        self.pen.line([self.at(*p) for p in points], "#" + color, width=width)

    def dot(self, color, x, y, radius=0):
        x, y = self.at(x, y)
        if radius:
            self.pen.ellipse(
                (x - radius, y - radius, x + radius, y + radius), "#" + color
            )
        else:
            self.pen.point((x, y), "#" + color)


class Shape(NamedTuple):
    # Absolute positions within a standing frame and local drawing scales.
    x: float
    y: float
    sx: float
    sy: float
    hx: float
    hy: float
    head: float
    tx: float
    ty: float


SHAPES = {
    "round": Shape(23, 29, 0.48, 0.52, 30, 20, 0.47, 5, 37),
    "long": Shape(23, 28, 0.49, 0.48, 31, 19, 0.44, 3, 38),
    "upright": Shape(23, 28, 0.47, 0.52, 29, 18, 0.46, 5, 39),
    "tiny": Shape(23, 30, 0.43, 0.46, 29, 22, 0.43, 6, 37),
    "beefy": Shape(23, 29, 0.51, 0.52, 29, 19, 0.51, 6, 37),
    "tit": Shape(27, 30, 0.42, 0.46, 33, 22, 0.43, 3, 36),
    "longtail": Shape(29, 31, 0.37, 0.44, 34, 24, 0.40, 3, 40),
    "thrush": Shape(23, 26, 0.51, 0.52, 30, 17, 0.43, 4, 35),
    "wren": Shape(23, 30, 0.44, 0.48, 29, 23, 0.43, 8, 18),
    "slim": Shape(23, 29, 0.47, 0.42, 30, 22, 0.41, 5, 36),
    "flat": Shape(23, 30, 0.53, 0.46, 31, 24, 0.40, 5, 31),
    "magpie": Shape(27, 27, 0.44, 0.49, 33, 18, 0.39, 2, 41),
    "climb": Shape(23, 27, 0.43, 0.57, 29, 16, 0.43, 8, 41),
    "crow": Shape(22, 28, 0.55, 0.56, 29, 17, 0.47, 3, 35),
    "dove": Shape(23, 28, 0.56, 0.55, 31, 16, 0.38, 4, 37),
    "king": Shape(21, 28, 0.46, 0.52, 25, 18, 0.52, 8, 37),
    "pheasant": Shape(28, 27, 0.47, 0.48, 36, 14, 0.32, 2, 39),
    "duck": Shape(21, 30, 0.64, 0.47, 30, 18, 0.41, 4, 26),
    "swallow": Shape(25, 31, 0.50, 0.40, 33, 24, 0.40, 5, 36),
    "wagtail": Shape(28, 26, 0.42, 0.41, 34, 19, 0.38, 2, 34),
}


def plumage_mask(b, key, p):
    """Head markings are set around the eye at (7, -1), looking right."""
    crown, cheek = p.crown, p.cheek
    # The continuous cheek curve merges with the neck at lower right.
    b.poly(
        shade(crown),
        (-18, 6),
        (-18, -1),
        (-15, -8),
        (-10, -13),
        (-5, -16),
        (5, -16),
        (11, -13),
        (15, -9),
        (17, -5),
        (17, 4),
        (14, 11),
        (9, 16),
        (4, 18),
        (-9, 17),
        (-16, 14),
        (-14, 11),
        (-19, 11),
    )
    b.poly(
        crown,
        (-17, 4),
        (-16, -6),
        (-12, -12),
        (-6, -16),
        (5, -16),
        (11, -13),
        (15, -9),
        (17, -4),
        (17, 3),
        (12, 10),
        (0, 13),
        (-8, 10),
        (-13, 11),
    )
    if key in ("yellow_throated_bunting", "rustic_bunting", "coal_tit"):
        crest = -22 if key == "yellow_throated_bunting" else -18
        b.poly(
            crown,
            (-15, -6),
            (-13, -13),
            (-18, crest),
            (-9, crest + 2),
            (-4, -15),
            (-6, crest),
            (5, -16),
            (11, -11),
        )
        b.line(light(crown, 0.22), (-16, crest + 1), (-10, crest + 3), (-5, -12))
    if key in ("brown_eared_bulbul", "eurasian_jay", "common_kingfisher"):
        b.poly(
            crown,
            (-15, 0),
            (-22, -6),
            (-15, -6),
            (-22, -12),
            (-13, -10),
            (-18, -16),
            (-9, -13),
            (-10, -18),
            (1, -15),
            (1, -7),
        )
        b.poly(
            light(crown, 0.28), (-18, -14), (-10, -12), (-14, -16), (2, -12), (-4, -7)
        )
    if key == "ring_necked_pheasant":
        b.poly(PINE, (-14, -6), (-20, -18), (-13, -14), (-6, -6))
    if key == "carrion_crow":
        b.poly(crown, (0, -15), (7, -15), (18, -9), (21, -5), (16, 2), (4, 2))
    # Sunward facets and paired crown strokes.
    b.poly(
        light(crown, 0.15),
        (-16, -6),
        (-12, -12),
        (-6, -16),
        (5, -16),
        (10, -13),
        (2, -13),
        (5, -11),
        (-5, -12),
        (-3, -10),
        (-11, -9),
    )
    b.line(light(crown, 0.41), (-12, -11), (-6, -14), (-2, -14))
    if b.large:
        b.line(light(crown, 0.34), (-14, -7), (-10, -9))
        b.line(light(crown, 0.26), (1, -14), (6, -13))
        b.line(shade(crown, 0.22), (-8, -5), (-5, -6))
    if crown != cheek:
        b.poly(
            shade(cheek, 0.21),
            (-13, 2),
            (-6, -2),
            (8, -3),
            (16, -5),
            (16, 6),
            (10, 12),
            (2, 14),
            (-8, 13),
            (-14, 9),
            (-11, 8),
        )
        b.poly(
            cheek,
            (-11, 4),
            (-5, -2),
            (11, -3),
            (16, -4),
            (16, 6),
            (9, 10),
            (2, 12),
            (-5, 10),
            (-9, 8),
            (-6, 7),
        )
    if key == "tree_sparrow":
        b.poly(
            WHITE,
            (-14, 6),
            (-10, 1),
            (-4, -1),
            (6, -1),
            (3, 5),
            (-4, 12),
            (-10, 13),
            (-7, 10),
            (-13, 11),
        )
        b.poly(BLACK, (-9, 4), (-6, 2), (-2, 3), (0, 6), (-3, 9), (-7, 8))
        b.poly(
            BLACK,
            (6, -1),
            (16, -3),
            (16, 5),
            (14, 12),
            (9, 18),
            (3, 16),
            (1, 12),
            (8, 7),
            (12, 3),
        )
    elif key == "brown_eared_bulbul":
        b.poly(
            "96412d", (-17, 5), (-6, 0), (2, 3), (-1, 9), (-12, 12), (-10, 9), (-16, 9)
        )
        b.poly("dc7745", (-14, 6), (-6, 2), (-1, 3), (-7, 5), (-5, 6), (-12, 8))
        b.poly("e7e2da", (2, 5), (13, 5), (12, 9), (8, 14), (7, 11), (2, 14))
    elif key in (
        "japanese_tit",
        "coal_tit",
        "varied_tit",
        "marsh_tit",
        "azure_winged_magpie",
    ):
        b.poly(
            crown,
            (-17, 6),
            (-16, -4),
            (13, -6),
            (17, -3),
            (17, 0),
            (10, 3),
            (5, 3),
            (-1, 0),
            (-6, 0),
            (-12, 6),
        )
        b.poly(cheek, (-11, 7), (-5, 2), (1, 2), (8, 6), (3, 10), (-6, 11))
        if key != "azure_winged_magpie":
            if key == "marsh_tit":
                b.poly(BLACK, (11, 4), (17, 3), (14, 11), (10, 13), (7, 11))
                b.poly(cheek, (-13, 10), (2, 7), (15, 13), (12, 18), (2, 19), (-11, 14))
            else:
                b.poly(
                    BLACK,
                    (14, 1),
                    (17, 2),
                    (16, 11),
                    (12, 18),
                    (5, 20),
                    (-4, 15),
                    (-11, 14),
                    (1, 11),
                    (10, 6),
                )
            if key == "coal_tit":
                b.poly(WHITE, (-17, -2), (-13, -4), (-13, 3), (-16, 9), (-18, 7))
            if key == "varied_tit":
                b.poly(MILK, (-16, -7), (-11, -11), (-9, -9), (-14, -5))
                b.poly(CHESTNUT, (-17, 8), (-12, 10), (-8, 14), (-14, 16), (-18, 12))
    elif key in (
        "large_billed_crow",
        "carrion_crow",
        "oriental_magpie",
        "chinese_grosbeak",
    ):
        b.poly(
            crown,
            (-12, -1),
            (14, -8),
            (16, 4),
            (11, 11),
            (3, 16),
            (-4, 11),
            (-1, 14),
            (-10, 13),
        )
        b.poly(shade(crown, 0.54), (0, 0), (11, -6), (17, -5), (16, 5), (6, 7))
        b.line("647194", (-11, 4), (-5, 7), (-2, 7))
    elif key == "feral_pigeon":
        b.poly("50548a", (-15, 5), (-3, 10), (13, 9), (11, 17), (1, 20), (-14, 16))
        b.poly(
            "10927f",
            (-16, 6),
            (-8, 10),
            (5, 13),
            (-2, 16),
            (-13, 13),
            (-10, 15),
            (-16, 13),
        )
        b.line("80dbc3", (-14, 9), (-7, 12), (-2, 12))
    elif key == "oriental_turtle_dove":
        b.poly(BLACK, (-16, 4), (-1, 9), (-4, 17), (-16, 13))
        for x in (-14, -10, -6):
            b.line(
                MILK,
                (x, 7 + (x + 14) // 3),
                (x + 2, 13 + (x + 14) // 3),
                width=2 if b.large else 1,
            )
    elif key == "daurian_redstart":
        b.poly(
            BLACK,
            (-16, 4),
            (-6, -4),
            (9, -7),
            (16, -5),
            (17, 4),
            (12, 16),
            (7, 19),
            (-5, 13),
            (-10, 10),
        )
        b.line(WHITE, (-12, -3), (-6, -7), (6, -8))
    elif key == "long_tailed_tit":
        b.poly(
            "3a3548",
            (-16, 7),
            (-16, -2),
            (-8, -8),
            (4, -9),
            (8, -7),
            (-4, -5),
            (-10, 1),
            (-12, 10),
        )
        b.poly("e6b196", (-18, 7), (-12, 10), (-4, 15), (-11, 14), (-17, 12))
    elif key in (
        "eurasian_nuthatch",
        "bull_headed_shrike",
        "black_naped_oriole",
        "meadow_bunting",
        "eastern_spot_billed_duck",
        "gray_headed_woodpecker",
    ):
        width = 5 if key in ("black_naped_oriole", "bull_headed_shrike") else 2
        b.poly(
            BLACK,
            (-18, 4),
            (-6, -2),
            (9, -1 - width),
            (17, -2),
            (17, 2),
            (7, width - 1),
            (0, width - 1),
            (-15, 4 + width),
        )
        if key in (
            "eurasian_nuthatch",
            "bull_headed_shrike",
            "meadow_bunting",
            "eastern_spot_billed_duck",
        ):
            b.line(
                MILK,
                (-10, -3),
                (1, -5 - width // 2),
                (13, -5 - width // 2),
                width=2 if b.large else 1,
            )
        if key in (
            "meadow_bunting",
            "eastern_spot_billed_duck",
            "gray_headed_woodpecker",
        ):
            b.poly(BLACK, (-12, 10), (0, 7), (14, 3), (7, 8), (-10, 14))
        if key == "gray_headed_woodpecker":
            b.poly(RED, (2, -16), (11, -13), (16, -8), (10, -9), (2, -12))
    elif key in (
        "japanese_pygmy_woodpecker",
        "great_spotted_woodpecker",
        "white_backed_woodpecker",
    ):
        mask = "694b43" if key == "japanese_pygmy_woodpecker" else BLACK
        b.poly(
            mask,
            (-18, -1),
            (-2, -5),
            (14, -6),
            (17, -2),
            (12, 0),
            (4, -1),
            (-1, 4),
            (-5, 4),
            (-10, 16),
            (-16, 14),
            (-12, 4),
            (-16, 6),
        )
        b.poly(mask, (-8, 7), (0, 6), (14, 2), (10, 6), (1, 9), (-2, 16), (-6, 14))
        b.poly(WHITE, (-18, 1), (-7, -4), (4, -4), (-3, 0), (-13, 5), (-17, 5))
        if key == "great_spotted_woodpecker":
            b.poly(RED, (-17, 0), (-14, -9), (-8, -12), (-8, -6), (-12, -2))
        if key == "white_backed_woodpecker":
            b.line("ffb16c", (-9, -12), (-3, -14), (4, -13))
    elif key in (
        "yellow_throated_bunting",
        "rustic_bunting",
        "naumanns_thrush",
        "dusky_thrush",
        "yellow_browed_warbler",
        "eastern_crowned_warbler",
        "eurasian_wren",
    ):
        stripe = {
            "yellow_throated_bunting": LEMON,
            "naumanns_thrush": "ffc385",
            "yellow_browed_warbler": "fff98a",
            "eastern_crowned_warbler": "f3ecae",
            "eurasian_wren": "ffd599",
        }.get(key, WHITE)
        b.poly(
            shade(crown, 0.6),
            (-15, 1),
            (-5, -3),
            (15, -5),
            (17, 0),
            (6, 0),
            (-1, 4),
            (-12, 5),
        )
        b.poly(
            stripe, (-16, -1), (-6, -7), (7, -9), (15, -7), (11, -5), (4, -5), (-8, -2)
        )
        if key == "eastern_crowned_warbler":
            b.line(stripe, (-11, -10), (-1, -13), (12, -11), width=2 if b.large else 1)
        if key in (
            "yellow_throated_bunting",
            "rustic_bunting",
            "naumanns_thrush",
            "dusky_thrush",
        ):
            b.poly(stripe, (-12, 12), (3, 6), (11, 4), (3, 10), (-10, 15))
            b.poly(p.chest, (3, 12), (13, 5), (16, 6), (13, 17), (8, 20))
    elif key == "eurasian_jay":
        b.poly(BLACK, (15, 3), (12, 10), (1, 16), (4, 10), (11, 5))
        for x in (-9, -4, 1, 6):
            b.line(shade(crown, 0.63), (x, -12), (x + 3, -7))
    elif key == "black_faced_bunting":
        b.poly(BLACK, (1, -3), (11, -6), (17, -3), (16, 6), (8, 9), (6, 4))
    elif key == "goldcrest":
        b.poly(
            BLACK,
            (-17, -3),
            (-13, -12),
            (-5, -16),
            (6, -16),
            (14, -11),
            (16, -6),
            (8, -9),
            (-5, -9),
            (-11, -5),
        )
        b.poly(
            LEMON,
            (-14, -8),
            (-7, -15),
            (2, -16),
            (11, -13),
            (14, -10),
            (4, -12),
            (-5, -11),
        )
        b.line(GOLD, (-6, -14), (0, -15), (9, -13))
    elif key == "ring_necked_pheasant":
        b.poly(
            RED,
            (-16, -1),
            (-9, -5),
            (6, -8),
            (15, -7),
            (15, 3),
            (8, 5),
            (5, 10),
            (-3, 11),
            (-7, 7),
            (-11, 9),
        )
        b.poly("b02833", (-13, 0), (-6, 3), (3, 6), (-3, 9), (-8, 6))
        b.poly(WHITE, (-17, 9), (-11, 12), (11, 15), (9, 18), (-12, 16), (-16, 13))
    elif key == "white_cheeked_starling":
        b.poly(
            BLACK,
            (-17, 1),
            (-9, -7),
            (15, -6),
            (17, 4),
            (13, 10),
            (4, 14),
            (7, 8),
            (3, 3),
            (-2, 1),
            (-9, 3),
        )
        b.poly(WHITE, (-14, 8), (-8, 4), (1, 3), (6, 6), (-1, 10), (-11, 13), (-7, 9))
    elif key == "hawfinch":
        b.poly("a4a8b8", (-17, 1), (-12, 8), (-6, 12), (-12, 16), (-16, 14))
        b.poly(BLACK, (5, -3), (16, -6), (17, 4), (13, 12), (7, 18), (3, 12), (10, 5))
    elif key == "barn_swallow":
        b.poly("d04d2c", (4, -12), (11, -12), (16, -8), (17, -3), (11, -6))
        b.poly("ce5131", (-5, 9), (5, 6), (16, 4), (15, 11), (7, 17), (1, 14))
    elif key == "eurasian_kestrel":
        b.poly(
            BLACK, (-8, 1), (4, -5), (16, -3), (11, 4), (7, 5), (1, 15), (0, 8), (2, 1)
        )
        b.poly(WHITE, (-8, -5), (-1, -8), (14, -6), (15, -3), (4, -6))
    elif key == "white_wagtail":
        b.poly(WHITE, (-9, 0), (1, -9), (14, -11), (17, -4), (16, 5), (9, 10), (-2, 10))
        b.poly(BLACK, (-12, 2), (11, -2), (17, -1), (16, 1), (9, 1), (-8, 5))
        b.poly(BLACK, (-12, 9), (4, 12), (15, 6), (14, 15), (7, 19), (-6, 15))
    elif key == "common_kingfisher":
        b.poly(WHITE, (-19, 5), (-12, 1), (-8, 7), (-14, 12), (-18, 10))
        b.poly(crown, (-13, 2), (-2, -5), (15, -5), (17, 1), (6, 1), (1, 4))
        b.poly("154d79", (-7, 10), (3, 7), (16, 2), (12, 7), (5, 10), (-2, 14))
        b.poly(WHITE, (3, 13), (16, 6), (14, 13), (8, 17))
        for x in (-13, -7, -1, 5):
            b.line("7de7f5", (x, -10), (x + 2, -8))
            b.line("44d5f2", (x + 3, -6), (x + 4, -5))
    elif key == "mallard":
        b.poly("0fa584", (-16, -2), (-10, -3), (-2, 7), (10, 7), (6, 11), (-7, 10))
        b.poly(WHITE, (-16, 10), (-8, 13), (12, 14), (11, 17), (-11, 16), (-16, 14))
    elif key == "whites_thrush":
        for x in (-13, -6, 1, 8):
            b.line("77432b", (x, -9), (x + 2, -7), (x + 4, -9))
        b.poly("80432a", (-14, 6), (-3, 2), (0, 5), (-7, 6), (-12, 10))
    elif key == "warbling_white_eye":
        b.poly(LEMON, (-5, 11), (15, 3), (16, 10), (8, 16), (2, 15))


def eyes(b, key, closed):
    x, y = 7, -1
    if closed:
        b.line(INK, (2, -1), (5, 2), (9, 2), (12, -1), width=2 if b.large else 1)
        if b.large:
            b.line(MILK, (4, -1), (6, 0), (9, 0), (11, -2))
        return
    radius = 4 if b.large else 1
    rim = {
        "warbling_white_eye": WHITE,
        "feral_pigeon": "ff812e",
        "eurasian_jay": "8bc9df",
        "eurasian_kestrel": LEMON,
        "oriental_turtle_dove": "f79956",
        "ring_necked_pheasant": GOLD,
        "brambling": "f7bf75",
        "white_wagtail": "d5bba7",
    }.get(key, "dfa96a")
    if key == "warbling_white_eye":
        b.dot(WHITE, x, y, radius + (3 if b.large else 2))
    else:
        b.dot("3e2931", x, y, radius + 1)
        if b.large or key in ("feral_pigeon", "eurasian_kestrel", "eurasian_jay"):
            b.dot(rim, x, y, radius + 1)
    b.dot(EYE, x, y, radius)
    u, v = b.at(x, y)
    if b.large:
        b.pen.line([(u - 1, v + 3), (u + 1, v + 3), (u + 2, v + 2)], "#9c5534")
        b.pen.rectangle((u - 2, v - 2, u - 1, v - 1), "#" + WHITE)
        b.pen.point((u - 2, v), "#" + WHITE)
        b.pen.point((u + 2, v + 1), "#" + WHITE)
    else:
        b.pen.point((u - 1, v - 1), "#" + WHITE)


BILLS = {
    # length, half-depth
    "tiny": (6, 2),
    "short": (8, 3),
    "fine": (11, 2),
    "cone": (9, 4),
    "heavy": (13, 6),
    "dove": (8, 3),
    "spear": (14, 2),
    "chisel": (15, 3),
    "hook": (8, 4),
    "raptor": (10, 5),
    "arched": (17, 5),
    "corvid": (13, 3),
    "dagger": (21, 3),
    "duck": (18, 4),
}


def bill(b, key, p):
    length, depth = BILLS[p.bill]
    tip = 16 + length
    c = p.beak
    if p.bill == "duck":
        b.poly(
            shade(c, 0.58),
            (14, -2),
            (19, -1),
            (24, 1),
            (tip, 2),
            (tip + 1, 4),
            (tip - 2, 7),
            (22, 8),
            (14, 6),
        )
        b.poly(c, (15, -2), (23, 0), (tip, 2), (tip, 4), (21, 5), (14, 3))
        b.line(light(c, 0.55), (17, -1), (24, 1), (tip - 3, 2))
        b.dot(shade(c, 0.79), 21, 2)
        if key == "eastern_spot_billed_duck":
            b.poly(
                LEMON, (tip - 5, 1), (tip, 2), (tip + 1, 4), (tip - 2, 6), (tip - 5, 5)
            )
        return
    if p.bill in ("hook", "raptor", "arched"):
        b.poly(
            shade(c, 0.58),
            (14, 3 - depth),
            (16, 2 - depth),
            (tip - 5, 1 - depth),
            (tip - 1, -1),
            (tip, 4),
            (tip - 2, 8),
            (tip - 4, 5),
            (15, 7),
            (13, 3),
        )
        b.poly(
            c,
            (14, 2 - depth),
            (18, 2 - depth),
            (tip - 4, 2 - depth),
            (tip - 1, 0),
            (tip, 5),
            (tip - 5, 3),
            (14, 2),
        )
        if p.bill == "raptor":
            b.poly(
                BLACK,
                (tip - 6, -3),
                (tip - 2, -2),
                (tip, 2),
                (tip - 2, 8),
                (tip - 5, 3),
            )
        b.line(light(c, 0.52), (16, 2 - depth), (tip - 5, 2 - depth), (tip - 2, 0))
        return
    pt = 1 if p.bill in ("dagger", "chisel", "spear") else 3
    b.poly(
        shade(c, 0.48),
        (13, 1),
        (16, 1 - depth),
        (tip, pt),
        (18, 3 + depth),
        (14, 3 + depth),
    )
    b.poly(c, (13, 1), (15, 1 - depth), (19, 1 - depth), (tip, pt), (16, 2))
    b.line(light(c, 0.54), (15, 1 - depth), (19, 1 - depth), (tip - 3, pt - 1))
    if b.large:
        b.line(shade(c, 0.77), (15, 2), (tip, pt))
        b.dot(shade(c, 0.66), 18, 3 - depth)
    if p.bill == "dove":
        b.poly(WHITE, (13, -1), (17, -3), (20, 0), (15, 1))


def body(b, key, p):
    """Chest in front of a shaded mantle. Lower feathers point out of the contour."""
    base, chest = p.belly, p.chest
    b.poly(
        shade(base),
        (-23, 6),
        (-21, -2),
        (-12, -12),
        (-4, -15),
        (11, -16),
        (18, -11),
        (21, -2),
        (21, 4),
        (18, 11),
        (12, 16),
        (5, 18),
        (-6, 18),
        (-14, 14),
        (-19, 10),
        (-23, 10),
    )
    b.poly(
        shade(base, 0.13),
        (-19, 8),
        (-5, -12),
        (15, -13),
        (21, -2),
        (21, 3),
        (17, 10),
        (11, 14),
        (0, 16),
        (-7, 14),
        (-6, 16),
        (-15, 11),
    )
    b.poly(
        base,
        (-8, 2),
        (2, -13),
        (17, -13),
        (21, -3),
        (21, 2),
        (16, 9),
        (12, 12),
        (6, 13),
        (8, 10),
        (1, 13),
        (2, 10),
        (-6, 11),
    )
    b.poly(
        shade(chest, 0.15),
        (-8, -8),
        (-1, -15),
        (16, -18),
        (21, -4),
        (20, 2),
        (16, 5),
        (15, 3),
        (10, 6),
        (9, 4),
        (4, 4),
        (-3, 0),
    )
    b.poly(
        chest,
        (1, -9),
        (5, -18),
        (15, -18),
        (20, -10),
        (21, -3),
        (19, 1),
        (17, 0),
        (13, 3),
        (11, 1),
        (5, 1),
    )
    if key in ("japanese_tit", "white_wagtail", "oriental_magpie", "barn_swallow"):
        width = 8 if key == "japanese_tit" else 15
        depth = 17 if key == "japanese_tit" else 6
        b.poly(
            BLACK,
            (15 - width, -10),
            (19, -16),
            (21, -3),
            (17, 2),
            (6, depth),
            (12 - width, depth - 3),
            (15 - width, -1),
        )
    if key in (
        "great_spotted_woodpecker",
        "white_backed_woodpecker",
        "eastern_crowned_warbler",
    ):
        b.poly(
            LEMON if key == "eastern_crowned_warbler" else RED,
            (-19, 10),
            (0, 8),
            (-7, 17),
            (-14, 14),
        )
    if key in ("pale_thrush", "gray_backed_thrush", "meadow_bunting"):
        b.poly(
            "dd7336" if key == "gray_backed_thrush" else "bc6639",
            (-16, -4),
            (3, -4),
            (8, 2),
            (3, 12),
            (-5, 16),
            (-15, 11),
        )
    if key in (
        "white_backed_woodpecker",
        "brown_eared_bulbul",
        "eurasian_kestrel",
        "meadow_bunting",
        "japanese_pygmy_woodpecker",
        "yellow_throated_bunting",
        "black_faced_bunting",
        "naumanns_thrush",
        "rustic_bunting",
        "whites_thrush",
        "dusky_thrush",
        "ring_necked_pheasant",
        "eastern_spot_billed_duck",
    ):
        marks = {
            "naumanns_thrush": CHESTNUT,
            "brown_eared_bulbul": MILK,
            "rustic_bunting": "a55033",
            "ring_necked_pheasant": "672e29",
            "eastern_spot_billed_duck": "a57547",
        }.get(key, "624039")
        scales = key in (
            "naumanns_thrush",
            "whites_thrush",
            "dusky_thrush",
            "ring_necked_pheasant",
            "eastern_spot_billed_duck",
        )
        for x, y in [
            (6, -6),
            (11, -5),
            (17, -6),
            (3, -1),
            (9, 0),
            (14, 1),
            (18, -1),
            (5, 4),
            (10, 5),
            (15, 5),
            (7, 9),
        ]:
            if scales:
                b.poly(
                    marks,
                    (x - 2, y),
                    (x, y + 1),
                    (x + 2, y),
                    (x + 1, y + 3),
                    (x - 1, y + 3),
                )
            else:
                b.poly(marks, (x, y), (x - 2, y + 4), (x + 1, y + 1))
        if key == "rustic_bunting":
            b.poly(marks, (1, -4), (21, -7), (20, -1), (5, 0))
    if key == "feral_pigeon":
        b.poly("65508f", (-8, -17), (17, -21), (19, -9), (10, -3), (2, -1), (-5, -4))
        b.poly(PINE, (-4, -18), (12, -22), (18, -11), (10, -9), (2, -7), (-4, -11))
        b.line("50c994", (3, -10), (12, -13), (17, -15))
    if key in ("mallard", "ring_necked_pheasant"):
        b.poly(WHITE, (1, -15), (16, -19), (18, -14), (3, -11))
    if key == "common_kingfisher":
        b.poly(PEACH, (2, -10), (16, -6), (21, -5), (21, 1), (14, 9), (5, 12))


def wing(b, key, p):
    """Folded primaries, secondaries and the small shoulder coverts."""
    c, prim = p.back, p.remiges
    tip = (
        -32
        if key in ("barn_swallow", "black_naped_oriole", "eurasian_kestrel")
        else -25
    )
    b.poly(
        shade(prim, 0.71),
        (tip, 11),
        (-21, 0),
        (-13, -11),
        (-7, -13),
        (0, -13),
        (5, -9),
        (6, -3),
        (4, 3),
        (-5, 8),
        (-9, 8),
        (-15, 11),
    )
    b.poly(
        prim,
        (tip + 1, 9),
        (-17, -5),
        (-5, -11),
        (3, -6),
        (2, 2),
        (-6, 6),
        (-11, 7),
        (-17, 9),
    )
    shaft = light(prim, 0.4)
    if key == "oriental_magpie":
        shaft = "37d6c9"
    elif key == "oriental_greenfinch":
        shaft = LEMON
    elif key in ("long_tailed_tit", "white_wagtail"):
        shaft = WHITE
    b.line(shaft, (tip + 2, 8), (-16, 6), (-7, 1), width=2 if b.large else 1)
    b.line(light(prim, 0.23), (tip + 2, 4), (-14, 1), (-9, -2))
    b.poly(
        shade(c, 0.49),
        (-21, 1),
        (-15, -9),
        (-8, -13),
        (-2, -14),
        (4, -11),
        (6, -7),
        (6, -3),
        (4, 2),
        (0, 4),
        (-7, 6),
        (-3, 2),
        (-15, 5),
        (-11, 1),
    )
    b.poly(
        c,
        (-20, -1),
        (-13, -10),
        (-8, -13),
        (-2, -13),
        (4, -11),
        (5, -7),
        (4, -2),
        (-1, 2),
        (-5, 3),
        (-1, -1),
        (-10, 2),
        (-8, -1),
        (-16, 2),
        (-12, -2),
    )
    b.poly(
        light(c, 0.25),
        (-16, -5),
        (-11, -11),
        (-4, -13),
        (1, -12),
        (4, -9),
        (-4, -9),
        (-2, -7),
        (-11, -6),
        (-9, -8),
    )
    if key in (
        "great_spotted_woodpecker",
        "oriental_magpie",
        "daurian_redstart",
        "bull_headed_shrike",
        "brambling",
        "chinese_grosbeak",
        "hawfinch",
    ):
        x = -9 if key in ("daurian_redstart", "bull_headed_shrike") else -6
        y = -11 if key in ("great_spotted_woodpecker", "oriental_magpie") else -6
        b.poly(WHITE, (-16, -1), (x, y), (2, y), (-3, y + 5), (-9, 1), (-17, 3))
    if key in (
        "yellow_browed_warbler",
        "eastern_crowned_warbler",
        "japanese_tit",
        "coal_tit",
        "goldcrest",
        "tree_sparrow",
        "white_wagtail",
        "gray_backed_thrush",
    ):
        stripe = {
            "eastern_crowned_warbler": "b1b77d",
            "tree_sparrow": "ffe39e",
            "yellow_browed_warbler": "fffd9c",
            "gray_backed_thrush": "a3b8d6",
        }.get(key, WHITE)
        b.poly(shade(prim, 0.42), (-15, -5), (-9, -6), (-3, 1), (-11, 5), (-18, 1))
        b.line(
            stripe, (-15, -5), (-11, -2), (-6, 1), (-3, 1), width=2 if b.large else 1
        )
        if key in (
            "coal_tit",
            "yellow_browed_warbler",
            "goldcrest",
            "tree_sparrow",
            "white_wagtail",
        ):
            b.line(stripe, (-19, -1), (-15, 2), (-9, 4), width=2 if b.large else 1)
    if key in (
        "white_backed_woodpecker",
        "japanese_pygmy_woodpecker",
        "great_spotted_woodpecker",
        "eurasian_wren",
    ):
        fleck = "f8bf77" if key == "eurasian_wren" else WHITE
        for i in range(3 if key == "great_spotted_woodpecker" else 5):
            x = i * 4 - 21
            y = 3 - i * 3
            b.line(fleck, (x, y), (x + 4, y + 3), width=2 if b.large else 1)
            b.line(fleck, (x + 7, y + 4), (x + 10, y + 5))
    if key in ("eurasian_jay", "mallard", "eastern_spot_billed_duck"):
        b.poly(WHITE, (-21, 0), (-11, -8), (-4, 0), (-14, 7))
        b.poly(BLUE, (-19, 0), (-12, -6), (-6, 0), (-14, 5))
        if key == "eurasian_jay":
            for i in range(4):
                b.line("14316b", (-18 + i * 2, -i), (-14 + i * 2, 5 - i * 2))
    if key == "oriental_greenfinch":
        b.poly(LEMON, (-24, 8), (-17, -5), (-12, -4), (-14, 0))
    if key == "black_naped_oriole":
        b.poly(BLACK, (-24, 6), (-13, -10), (-9, -6), (-9, 3), (-17, 7))
        b.line(LEMON, (-23, 6), (-14, 0), (-8, -4))
    if key in ("feral_pigeon", "gray_headed_woodpecker", "azure_winged_magpie"):
        b.line(prim, (-10, -9), (-6, -2), (-1, 1), width=3 if b.large else 2)
        b.line(prim, (-15, -6), (-11, 1), (-6, 4), width=3 if b.large else 2)
    if key in (
        "oriental_turtle_dove",
        "whites_thrush",
        "ring_necked_pheasant",
        "eurasian_kestrel",
        "eastern_spot_billed_duck",
        "tree_sparrow",
        "meadow_bunting",
        "rustic_bunting",
        "yellow_throated_bunting",
        "black_faced_bunting",
        "dusky_thrush",
        "naumanns_thrush",
    ):
        for i, (x, y) in enumerate(
            [
                (-10, -8),
                (-4, -10),
                (1, -8),
                (-7, -4),
                (-1, -3),
                (-12, -1),
                (-16, -3),
                (-6, 1),
            ]
        ):
            if i >= 5 and key == "tree_sparrow":
                break
            b.poly(
                shade(prim, 0.38),
                (x - 2, y),
                (x + 2, y - 1),
                (x + 1, y + 2),
                (x - 3, y + 3),
            )
            if b.large:
                b.line(light(c, 0.58), (x - 3, y + 2), (x - 1, y + 3), (x + 1, y + 2))
    if key in ("common_kingfisher", "oriental_dollarbird", "gray_headed_woodpecker"):
        for x, y in [(-15, -4), (-10, -6), (-4, -8), (-8, -2), (-2, -4), (-13, 1)]:
            b.line(light(c, 0.73), (x, y), (x + 1, y))
    elif b.large:
        b.line(light(c, 0.42), (-11, -10), (-7, -11), (-4, -11))


def tail(image, key, p, x, y, tx, ty):
    angle = math.degrees(math.atan2(ty - y, tx - x))
    length = math.hypot(tx - x, ty - y)
    b = Brush(image, x, y, length / 18, 0.6, angle)
    c = {
        "daurian_redstart": "fc7430",
        "ring_necked_pheasant": "b86b37",
        "eurasian_kestrel": "949ab0",
        "common_kingfisher": BLUE,
        "oriental_magpie": "167e91",
        "eurasian_wren": "b87044",
    }.get(key, p.remiges)
    if p.shape == "swallow":
        b.poly(c, (0, -4), (18, -7), (9, 0), (18, 6), (0, 4))
        b.line(WHITE, (6, -3), (9, -4))
        b.line(WHITE, (6, 3), (9, 4))
        return
    if p.shape in ("pheasant", "climb", "wagtail", "magpie", "longtail"):
        b.poly(shade(c, 0.56), (0, -5), (12, -3), (18, 0), (14, 3), (0, 5))
        b.poly(c, (0, -2), (16, 0), (18, 1), (0, 5))
        b.line(
            WHITE if key in ("white_wagtail", "long_tailed_tit") else light(c, 0.46),
            (2, 4),
            (16, 1),
        )
        if p.shape == "magpie":
            b.line("86e7db" if key == "oriental_magpie" else "c8eeff", (6, 1), (14, 0))
            b.line(shade(c, 0.67), (5, -2), (11, -2))
    else:
        d = 6 if p.shape == "dove" else 4
        b.poly(shade(c, 0.51), (0, -4), (17, -d), (16, 0), (18, d), (0, 4))
        b.poly(c, (0, -1), (14, -d + 2), (16, 2), (0, 4))
        b.line(light(c, 0.4), (2, 3), (16, d - 1))
    if key in ("eurasian_wren", "ring_necked_pheasant"):
        for i in (5, 9, 13):
            b.line("533333", (i, -2), (i + 1, 2))
    if key == "eurasian_kestrel":
        b.line(BLACK, (15, -3), (15, 3), width=2)


def legs(image, key, p, x, y, action, f):
    if action == "sleep":
        return
    b = Brush(image, x, 42, 1)
    color = {
        "white_cheeked_starling": PEACH,
        "mallard": "f58230",
        "eastern_spot_billed_duck": PEACH,
        "common_kingfisher": "e85b3e",
        "eurasian_kestrel": GOLD,
        "feral_pigeon": "dd6e62",
        "oriental_turtle_dove": "e97754",
    }.get(key, "98583d")
    for sign in (1, -1):
        move = action == "move"
        step = sign * (3, 0, -3, 0)[f] if move else 0
        lift = (2 if sign == 1 else 0) if f == 1 else (2 if sign == -1 else 0)
        v = -lift if move else 0
        u = sign * 3 + step
        leg = shade(color) if sign == 1 else color
        b.line(leg, (sign * 2, int(y - 38)), (sign * 2 - 1, -4), (u, v - 1), (u + 2, v))
        b.line(leg, (u - 1, v), (u + 2, v))
        if p.shape == "duck":
            b.poly(leg, (u - 2, v), (u, v - 3), (u + 4, v))
        b.dot(light(color), u + 1, v - 1)


def flight_wing(image, key, p, x, y, f, far):
    """Four wing beats, shoulder to wrist to splayed fingered primaries."""
    # The far wing is foreshortened and shifted towards the head.
    angles = (0, -43, -157, -95) if far else (0, -56, -152, -99)
    b = Brush(
        image,
        x + (6 if far else (0 if f == 1 else -2)),
        y - (4 if far else 0),
        0.82 if far else 0.9,
        0.77 if far else 0.88,
        angles[f],
    )
    coverts = shade(p.back) if far else p.back
    prim = shade(p.remiges) if far else p.remiges
    if p.shape == "swallow":
        b.poly(prim, (-4, -1), (-11, -20), (0, -11), (5, -8), (6, -4), (4, 1))
    else:
        b.poly(
            shade(prim, 0.46),
            (-6, 0),
            (-11, -6),
            (-15, -12),
            (-11, -11),
            (-15, -16),
            (-10, -14),
            (-13, -19),
            (-8, -16),
            (-9, -21),
            (-3, -17),
            (1, -13),
            (5, -7),
            (6, -4),
            (5, 1),
        )
        b.poly(
            prim,
            (-7, -1),
            (-13, -10),
            (-9, -8),
            (-14, -15),
            (-8, -12),
            (-11, -18),
            (-6, -14),
            (-7, -20),
            (0, -13),
            (4, -6),
        )
        shaft = light(prim, 0.43)
        b.line(shaft, (-12, -16), (-6, -10))
        b.line(shaft, (-8, -20), (-3, -14))
    if key in (
        "oriental_dollarbird",
        "eurasian_jay",
        "oriental_greenfinch",
        "great_spotted_woodpecker",
        "daurian_redstart",
        "oriental_magpie",
    ):
        patch = {
            "oriental_dollarbird": "8fefff",
            "eurasian_jay": BLUE,
            "oriental_greenfinch": LEMON,
        }.get(key, WHITE)
        b.poly(patch, (-9, -10), (-4, -14), (1, -11), (1, -6), (-5, -7))
    b.poly(
        shade(coverts, 0.38),
        (-7, 0),
        (-10, -8),
        (-7, -6),
        (-6, -11),
        (-1, -9),
        (1, -12),
        (5, -7),
        (6, -2),
        (4, 1),
        (0, 3),
    )
    b.poly(
        coverts,
        (-5, 0),
        (-7, -5),
        (-2, -4),
        (-4, -9),
        (1, -7),
        (1, -11),
        (5, -7),
        (6, -3),
        (2, 1),
    )
    b.line(light(coverts, 0.52), (1, -10), (4, -7), (5, -4))


def inked(image):
    """A one-pixel silhouette with clipped corners, including for fine beaks."""
    out = Image.new("RGBA", image.size)
    mask = image.getchannel("A")
    ink = "#" + INK
    for dx, dy in [(0, -1), (-1, 0), (1, 0), (0, 1)]:
        out.paste(ink, (dx, dy, dx + image.width, dy + image.height), mask)
    out.paste(image, (0, 0), mask)
    return out


def face(b, key, p, closed=False):
    plumage_mask(b, key, p)
    if b.large:
        # Small breaks in the edges of larger colour fields suggest individual
        # feathers in the portrait. Keep these out of the native map sprites.
        if key in ("japanese_tit", "marsh_tit", "varied_tit", "coal_tit"):
            b.poly(p.cheek, (-11, 6), (-6, 3), (-3, 8), (-9, 10), (-8, 8), (-13, 10))
            b.line("d6a987", (-6, 8), (-3, 7))
            b.line("d6a987", (-3, 9), (-1, 8))
        if key in (
            "oriental_magpie",
            "large_billed_crow",
            "carrion_crow",
            "oriental_dollarbird",
        ):
            blue = (
                "397494"
                if key in ("oriental_magpie", "oriental_dollarbird")
                else "505987"
            )
            b.poly(
                blue,
                (-14, -8),
                (-8, -12),
                (0, -13),
                (-4, -11),
                (-1, -10),
                (-10, -8),
                (-8, -7),
                (-15, -4),
            )
            b.line(light(blue, 0.22), (-10, -10), (-5, -12))
            b.line(blue, (-11, 1), (-8, 3), (-5, 3))
            b.line(blue, (-9, 6), (-4, 8), (0, 8))
        if key in (
            "pale_thrush",
            "gray_backed_thrush",
            "oriental_greenfinch",
            "vinous_throated_parrotbill",
            "eurasian_wren",
            "brambling",
            "long_tailed_tit",
            "azure_winged_magpie",
            "warbling_white_eye",
            "eurasian_jay",
            "hawfinch",
        ):
            glint = light(p.cheek, 0.57) if p.cheek != WHITE else "edc8b6"
            b.line(glint, (-8, 5), (-4, 4))
            b.line(glint, (-5, 7), (-1, 6))
            b.line(shade(p.cheek, 0.19), (-9, 8), (-6, 9))
        if key == "tree_sparrow":
            b.line("d69058", (-10, -6), (-5, -8))
            b.line("e7a461", (-4, -9), (-2, -10))
            b.line("89606d", (-7, 4), (-5, 3))
    bill(b, key, p)
    eyes(b, key, closed)


def portrait_plumes(image, key, p):
    """Enlarged primary tips sweeping up from the left edge of a bust."""
    b = Brush(image, 0, 0, 1)
    if key in ("eurasian_jay", "mallard", "eastern_spot_billed_duck"):
        b.poly(WHITE, (3, 51), (14, 54), (21, 51), (17, 59), (4, 61))
        b.poly(BLUE, (3, 53), (10, 55), (19, 54), (15, 60), (3, 60))
        if key == "eurasian_jay":
            for i in (4, 8, 12, 16):
                b.line("12355a", (i, 54), (i - 1, 59))
    if key in (
        "varied_tit",
        "oriental_magpie",
        "long_tailed_tit",
        "brambling",
        "black_naped_oriole",
        "japanese_tit",
        "feral_pigeon",
        "azure_winged_magpie",
        "marsh_tit",
        "oriental_greenfinch",
        "barn_swallow",
        "oriental_dollarbird",
    ):
        primary = {
            "varied_tit": "5179a1",
            "oriental_magpie": "166289",
            "oriental_greenfinch": "7d8138",
        }.get(key, p.remiges)
        stripe = {
            "oriental_magpie": "28c8c0",
            "oriental_greenfinch": LEMON,
            "black_naped_oriole": LEMON,
            "japanese_tit": WHITE,
            "brambling": WHITE,
        }.get(key, light(primary, 0.48))
        low = (
            4
            if key
            in ("japanese_tit", "long_tailed_tit", "brambling", "azure_winged_magpie")
            else 0
        )
        b.poly(
            shade(primary),
            (3, 46 + low),
            (9, 49 + low),
            (15, 51 + low),
            (24, 50 + low),
            (19, 58),
            (12, 62),
            (3, 61),
        )
        b.poly(
            primary,
            (3, 48 + low),
            (10, 52 + low),
            (18, 53 + low),
            (13, 58 + low),
            (7, 60),
            (3, 60),
        )
        b.line(
            stripe,
            (3, 47 + low),
            (9, 50 + low),
            (17, 52 + low),
            (21, 52 + low),
            width=2,
        )
        b.line(stripe, (4, 54 + low), (9, 56 + low), (12, 56 + low))
    if key in (
        "tree_sparrow",
        "warbling_white_eye",
        "vinous_throated_parrotbill",
        "oriental_magpie",
        "japanese_tit",
        "azure_winged_magpie",
        "marsh_tit",
        "varied_tit",
        "long_tailed_tit",
        "oriental_greenfinch",
        "daurian_redstart",
        "brown_eared_bulbul",
        "oriental_turtle_dove",
        "pale_thrush",
        "gray_backed_thrush",
        "black_naped_oriole",
        "barn_swallow",
    ):
        hue = shade(p.chest, 0.23)
        b.line(hue, (33, 50), (32, 52), (30, 53))
        b.line(hue, (37, 51), (36, 53), (34, 54))
        b.line(light(p.chest, 0.24), (40, 48), (39, 50))


def portrait(key, p):
    image = Image.new("RGBA", (64, 64))
    shape = SHAPES[p.shape]
    x = 29
    size = max(1.02, min(1.21, shape.head * 2.55))
    if p.bill == "dagger":
        size = 0.97
    x = min(x, 60 - (16 + BILLS[p.bill][0]) * size)
    y = (
        24
        if key not in ("yellow_throated_bunting", "coal_tit", "rustic_bunting")
        else 28
    )
    body(Brush(image, 25, 55, 1.37, 1.50, -13), key, p)
    wing(Brush(image, 22, 54, 1.10, 1.29, -14), key, p)
    portrait_plumes(image, key, p)
    face(Brush(image, x, y, size, angle=-2), key, p)
    # Taper the lower breast into a softly rounded heraldic bust.
    crop = ImageDraw.Draw(image)
    crop.polygon(
        [
            (0, 0),
            (2, 0),
            (2, 54),
            (4, 58),
            (9, 60),
            (17, 61),
            (40, 61),
            (47, 59),
            (53, 54),
            (63, 52),
            (63, 63),
            (0, 63),
        ],
        (0, 0, 0, 0),
    )
    return inked(image)


def sprite(key, p, action, f):
    if action == "portrait":
        return portrait(key, p)
    image = Image.new("RGBA", (48, 48))
    shape = SHAPES[p.shape]
    x, y, sx, sy, hx, hy, head, tx, ty = shape
    angle = -3
    tilt = 0
    flip = closed = False
    if action == "idle":
        hy -= f
        ty += f * 2
        angle -= f * 5
    elif action == "move":
        y -= f % 2
        hx += (1, 0, 1, -1)[f]
        hy += (1, -1, 0, -2)[f]
        ty += (0, -2, 1, -1)[f]
        angle = (3, -6, 2, -3)[f]
    elif action == "sleep":
        y = 42 - 17 * sy
        hx, hy = x + 5, y - 7
        ty = min(41, ty + 3)
        angle, flip, closed = -40, True, True
    elif action == "preen":
        hx = x + (6, 5, 7)[f]
        hy = y - (10, 8, 11)[f]
        angle = (-32, -44, -58)[f]
        ty += (0, -2, 1)[f]
        flip = True
        closed = f == 1
    elif action in ("drink", "peck"):
        reach = (16 + BILLS[p.bill][0]) * head
        if action == "drink" and f == 2:
            hx, hy, angle = x + 6, y - 10, -32
        else:
            deep = f == 1
            angle = (60 if deep else 33) + (10 if deep else -18) * (action == "peck")
            hx = x + 11
            hy = (42 - math.sin(math.radians(angle)) * reach - 1) if deep else y
            tilt = 19 if deep else 9
            ty -= 8 if deep else 5
            y += 1
    elif action == "fly":
        x, y = 23, 24 + (1, 0, -1, 0)[f]
        hx, hy, angle = 34, y - 4, -3
        ty = y + (2, 4, 2, 1)[f]
        tx = min(tx, 5)
        tilt = 13
        flight_wing(image, key, p, x, y, f, True)
    # Allow room for a broad bill, including in a lunge.
    if not flip:
        reach = (17 + BILLS[p.bill][0]) * head
        hx = min(hx, 44 - math.cos(math.radians(angle)) * reach, 45 - head * 19)
    tx = max(tx, 3 if p.shape in ("pheasant", "wagtail", "magpie", "longtail") else 4)
    ty = max(6, min(ty, 41))
    tail(image, key, p, x - 5, y + 2, tx, ty)
    if action != "fly":
        legs(image, key, p, x, y, action, f)
    # Neck bridges separated joints only in long-necked silhouettes.
    throat = Brush(image, 0, 0, 1)
    throat.line(
        p.chest,
        (x + 4, y - 2),
        (hx - 1, hy + 2),
        width=8 if p.shape == "pheasant" else 11,
    )
    body(Brush(image, x, y, sx, sy, tilt), key, p)
    if action != "fly" and action != "sleep":
        wing(Brush(image, x, y, sx, sy, tilt), key, p)
    face(Brush(image, hx, hy, head, angle=angle, flip=flip), key, p, closed)
    if action == "sleep":
        wing(Brush(image, x, y, sx, sy), key, p)
    if action == "fly":
        flight_wing(image, key, p, x, y, f, False)
    if action == "drink" and f == 2:
        dx, dy = Brush(image, hx, hy, head, angle=angle).at(16 + BILLS[p.bill][0], 2)
        throat.poly(
            "62dbf3", (dx, dy + 3), (dx - 1, dy + 5), (dx, dy + 6), (dx + 1, dy + 5)
        )
        throat.dot(WHITE, dx, dy + 4)
    return inked(image)


def build():
    with (ASSETS / "birds/atlas/birds.json").open(encoding="utf-8") as metadata:
        layout = json.load(metadata)
    if FEATHERS.keys() != layout["frames"].keys():
        raise ValueError("The bird roster differs from the illustrated species list")
    atlas = Image.new("RGBA", (layout["width"], layout["height"]))
    for key, actions in layout["frames"].items():
        for action, frames in actions.items():
            for f, (x, y, width, height) in enumerate(frames):
                image = sprite(key, FEATHERS[key], action, f)
                if image.size != (width, height):
                    raise ValueError(f"Incorrect tile size for {key}/{action}")
                atlas.paste(image, (x, y))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(OUTPUT, compress_level=9)
    return OUTPUT


if __name__ == "__main__":
    print(build())
