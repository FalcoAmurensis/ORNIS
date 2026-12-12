"""Daily deterministic ecology. Simulation coordinates are indices into a permanent 8px grid."""

import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

from .world_config import DEFAULT, TREE_FADE_DAYS, TREE_GAP_DAYS, TREE_SCALE

ASSETS = Path(__file__).resolve().parents[2] / "assets"
HABITATS = json.loads((ASSETS / "birds/habitats.json").read_text("utf8"))
WET = {"riverbank", "reedbed", "pond"}
FOREST = {"grove", "broadleaf", "understory", "pine"}
PLANTS = {
    "village": "fruit_tree",
    "stone": "crevice_rock",
    "grove": "cherry_tree",
    "broadleaf": "broadleaf_tree",
    "pine": "conifer_tree",
    "understory": "dense_scrub",
    "meadow": "tall_grass",
    "reedbed": "reed_clump",
    "riverbank": "overwater_perch",
    "pond": "reed_clump",
}
CURRENT_ART = json.loads((ASSETS / "art-v25/world/manifest.json").read_text("utf8"))[
    "assets"
]
# Old journals can still contain retired sprites during migration and replay.
ASSET_DATA = (
    json.loads((ASSETS / "world/manifest.json").read_text("utf8"))["assets"]
    | CURRENT_ART
)
WATER = {"open_water", "shallow_water"}
SOIL = {"short_grass", "leaf_litter", "needle_floor", "bare_soil", "gravel_bar"}
LEGACY_VARIANTS = {
    "village": ("fruit_tree", "dense_scrub", "fence_post", "eaves"),
    "stone": ("crevice_rock", "building_ledge", "fence_post"),
    "grove": ("cherry_tree", "fruit_tree", "dense_scrub"),
    "broadleaf": ("broadleaf_tree", "broadleaf_tree", "snag", "fallen_log"),
    "pine": ("conifer_tree", "conifer_tree", "hollow_trunk"),
    "understory": ("dense_scrub", "fern_patch", "thorn_scrub"),
    "meadow": ("tall_grass", "tall_grass", "thorn_scrub", "bare_soil"),
    "reedbed": ("reed_clump", "reed_clump", "tall_grass"),
    "riverbank": ("crevice_rock", "overwater_perch", "reed_clump"),
    "pond": ("reed_clump", "aquatic_plants", "dense_scrub"),
}
# A tree slot is resolved against its local soils at the time of growth.
VARIANTS = {
    "village": ("tree", "tree", "dense_scrub"),
    "stone": ("crevice_rock", "tree"),
    "grove": ("tree", "tree", "dense_scrub"),
    "broadleaf": ("tree", "tree", "tree", "fallen_log"),
    "pine": ("tree", "tree", "tree", "hollow_trunk"),
    "understory": ("tree", "dense_scrub", "fern_patch", "thorn_scrub"),
    "meadow": ("tree", "tall_grass", "tall_grass", "thorn_scrub"),
    "reedbed": ("tree", "tree", "reed_clump"),
    "riverbank": ("tree", "crevice_rock", "overwater_perch", "reed_clump"),
    "pond": ("tree", "reed_clump", "reed_clump"),
}
NESTS = {
    "barn_swallow": "mud_nest",
    "black_naped_oriole": "hanging_nest",
    "oriental_magpie": "stick_nest",
    "carrion_crow": "stick_nest",
    "large_billed_crow": "stick_nest",
}
VERSION = 1


def noise(x, y, seed):
    z = ((x * 374761393) ^ (y * 668265263) ^ seed) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 1274126177) & 0xFFFFFFFF
    return (z ^ (z >> 16)) / 4294967296


def key_seed(key):
    h = 2166136261
    for char in key:
        h = ((h ^ ord(char)) * 16777619) & 0xFFFFFFFF
    return h


def angle_delta(a, b):
    return (a - b + math.pi) % math.tau - math.pi


def river(x, y, phase):
    """Original moisture field for imports from older releases."""
    channel = abs(y - (315 + 43 * math.sin(x / 74 + phase) + 0.18 * (x - 500)))
    pool = math.hypot((x - 730) * 0.8, (y - 467) * 1.4)
    d = min(channel, pool / 2)
    return (
        "open_water"
        if d < 7
        else "shallow_water"
        if d < 14
        else "water_edge"
        if d < 21
        else "wet_mud"
        if d < 28
        else ""
    ), round(max(0, 1 - d / 85), 3)


def stream_points(seed):
    """Mirror art_v25/stream.js in normalized island coordinates, clear of the basin."""
    phase = noise(43, 55, seed) * math.tau
    bend = noise(131, 92, seed) * math.tau
    samples = math.ceil(2.5 * 435 / (8 * 0.45))
    nx, ny = math.cos(3 * math.pi / 4), math.sin(3 * math.pi / 4)
    points = []
    for i in range(samples + 1):
        u = 2.5 * (i / samples - 0.5)
        drift = (
            0.077 * math.sin(u * 8 + phase) + 0.029 * math.sin(14 * u + bend)
        ) * max(0, 1 - 0.84 * u * u)
        v = 0.59 * math.exp(-1.95 * u * u) + drift + 0.075 * u
        points.append(
            {
                "x": 500 + 435 * (ny * u + nx * v),
                "y": 355 + 299 * (-nx * u + ny * v),
                "width": 17.5
                + 3 * math.sin(10 * u + bend)
                + 1.6 * math.cos(u * 25 + phase),
            }
        )
    return points


def _stream_cells(rows, points):
    """Stamp the middle connected reach and its banks into the permanent grid."""
    at = {(r[0], r[1]): r for r in rows}
    distance = {}
    for point in points:
        x, y, width = point["x"], point["y"], point["width"]
        gx, gy = round(x / 8) * 8, round(y / 8) * 8
        for px in range(gx - 32, gx + 33, 8):
            for py in range(gy - 32, gy + 33, 8):
                pos = px, py
                if pos in at:
                    d = math.hypot(px - x, py - y) - width
                    if d < distance.get(pos, 8):
                        distance[pos] = d
    middle = points[(len(points) - 1) // 2]
    pending = [(round(middle["x"] / 8) * 8, round(middle["y"] / 8) * 8)]
    channel, bank = set(), set()
    while pending:
        pos = x, y = pending.pop()
        if pos in channel or pos not in distance:
            continue
        if distance[pos] > 0:
            bank.add(pos)
            continue
        channel.add(pos)
        pending.extend(((x - 8, y), (x + 8, y), (x, y - 8), (x, y + 8)))
    # Soil moisture continues past the visible bank. Derive it only from
    # the connected channel, so an offshore bend cannot seed a stray pond.
    for x, y in bank:
        for dx in range(-8, 9):
            for dy in range(-8, 9):
                row = at.get((x + dx * 8, y + dy * 8))
                if row is not None:
                    row[3] = max(row[3], round(0.9 - math.hypot(dx, dy) / 9, 3))
    for pos, row in at.items():
        if pos in channel:
            row[2:4] = ["open_water" if distance[pos] < -6 else "shallow_water", 1.0]
        elif pos in bank:
            row[2] = "water_edge"
        if row[3] > 0.7:
            row[4] = "reedbed"


def _coast_phase(seed):
    return (
        ((1664525 * seed + 1013904223) & 0xFFFFFFFF) / 4294967296 * math.tau
        if seed
        else 0
    )


def _island_norm(x, y, phase):
    dx, dy = (x - 500) / 435, (y - 355) / 299
    a = math.atan2(dy, dx)
    radius = (
        1
        + 0.055 * math.sin(a * 3 + 1 + phase)
        + 0.035 * math.cos(a * 5 - 1 - phase)
        + 0.022 * math.sin(a * 9 + 2 * phase)
    )
    return math.hypot(dx, dy) / radius


def terrain(seed, hydrology=None, *, points=None):
    phase = _coast_phase(seed)
    path = []
    for a in (0.4, 2.2, 3.7, 5.2):
        for j in range(61):
            t = j / 60
            path.append(
                (
                    500
                    + math.cos(a) * ((1 - t) ** 2 * 120 + t * t * 408)
                    + 2 * t * (1 - t) * 235 * math.cos(a + 0.16),
                    355
                    + math.sin(a) * ((1 - t) ** 2 * 101 + t * t * 276)
                    + 2 * t * (1 - t) * 165 * math.sin(a + 0.16),
                )
            )
    protected = set()
    for px, py in path:
        for x in range(round(px / 8) - 1, round(px / 8) + 2):
            for y in range(round(py / 8) - 1, round(py / 8) + 2):
                if math.hypot(x * 8 - px, y * 8 - py) < 6:
                    protected.add((x * 8, y * 8))
    rows = []
    for y in range(8, 720, 8):
        for x in range(8, 1000, 8):
            r = _island_norm(x, y, phase)
            if r >= 1 or math.hypot((x - 500) / 1.16, (y - 355) / 0.9) <= 113:
                continue
            water, moisture = hydrology(x, y, phase) if hydrology else ("", 0.0)
            elevation = round(
                (1 - r) * 0.65
                + 0.18 * (1 + math.sin(x / 79 + phase) * math.cos(y / 58)),
                3,
            )
            base = (
                "reedbed"
                if moisture > 0.7
                else "stone"
                if elevation < 0.15
                else "pine"
                if not hydrology and elevation > 0.56 and math.sin(x / 115 + phase) > 0
                else "broadleaf"
                if elevation > 0.46
                else "meadow"
            )
            rows.append([x, y, water, moisture, base, elevation, (x, y) in protected])
    if hydrology is None:
        _stream_cells(rows, points if points is not None else stream_points(seed))
    return rows


def ground_materials(rows, seed):
    """Freeze the legacy contour palette at creation, including possible future habitat transitions."""
    phase = noise(43, 55, seed) * math.tau
    columns = {h: [] for h in (*HABITATS["types"], "neutral")}
    for x, y, *_ in rows:
        contour = (
            math.sin(x / 78 + phase)
            + math.cos(y / 54 - phase)
            + 0.48 * math.sin((x + y) / 45)
        )
        village = (
            ("paddy_bund" if (x // 16) % 6 == 0 or (y // 16) % 4 == 0 else "paddy")
            if contour > 0.65
            else (
                "stone_paving"
                if contour < -0.9
                else "bare_soil"
                if contour > -0.48
                else "short_grass"
            )
        )
        forest = "short_grass" if contour > 1.35 else "leaf_litter"
        floors = {
            "village": village,
            "stone": "short_grass" if contour > 1.25 else "stone_paving",
            "grove": "leaf_litter" if contour > 0.12 else "short_grass",
            "understory": forest,
            "broadleaf": forest,
            "pine": "short_grass" if contour > 1.55 else "needle_floor",
            "meadow": "bare_soil" if contour < -1.15 else "short_grass",
            "riverbank": "gravel_bar",
        }
        for h, column in columns.items():
            column.append(floors.get(h, "short_grass"))
    return columns


class Grid:
    def __init__(self, rows, seed, materials=None):
        self.rows, self.seed = rows, seed
        self.coast_phase = _coast_phase(seed)
        self.materials = (
            materials if materials is not None else ground_materials(rows, seed)
        )
        self.at = {(x, y): i for i, (x, y, *_) in enumerate(rows)}
        self.near = [
            tuple(
                self.at[p]
                for p in ((x - 8, y), (x + 8, y), (x, y - 8), (x, y + 8))
                if p in self.at
            )
            for x, y, *_ in rows
        ]
        self.slope = [
            max((abs(r[5] - rows[j][5]) for j in self.near[i]), default=0)
            for i, r in enumerate(rows)
        ]
        self.angle = [math.atan2(y - 355, x - 500) for x, y, *_ in rows]
        self.random = [noise(x, y, seed) for x, y, *_ in rows]
        phase = noise(17, 43, seed) * math.tau
        self.contour = [
            0.5
            + 0.27 * math.sin(x / 47 + y / 61 + phase)
            + 0.18 * math.cos(y / 39 - phase)
            + 0.05 * (self.random[i] * 2 - 1)
            for i, (x, y, *_) in enumerate(rows)
        ]
        self.bowl = [
            max(0, 1 - math.hypot(x - 500, y - 355) / 460) for x, y, *_ in rows
        ]

    def floor(self, i, habitat):
        r = self.rows[i]
        original = r[7] if len(r) > 8 and habitat == r[8] else None
        return r[2] or original or self.materials[habitat][i]

    def distance(self, i, j):
        a, b = self.rows[i], self.rows[j]
        return math.hypot(a[0] - b[0], a[1] - b[1]) / 8

    def fits(self, i, key, locked, *, scale=1):
        x, y = self.rows[i][:2]
        art = ASSET_DATA[key]
        ax, ay = art["anchor"]
        w, h = art["size"]
        left, top = x - ax, y - ay
        right, bottom = left + w, top + h
        if scale != 1:
            # Round anchors like the renderer, leaving roots fixed on the grid.
            left = x - int(ax * scale + 0.5)
            top = y - int(ay * scale + 0.5)
            right = left + int(w * scale + 0.5)
            bottom = top + int(h * scale + 0.5)
            if any(
                _island_norm(px, py, self.coast_phase) > 0.99
                for px in (left, right)
                for py in (top, bottom)
            ):
                return False
        dx = 500 - max(left, min(500, right))
        dy = 355 - max(top, min(355, bottom))
        if (dx / 140) ** 2 + (dy / 109) ** 2 < 1:
            return False
        # A taller canopy leaves the original clearance around paths and edits.
        return all(
            (j := self.at.get((col * 8, row * 8))) is not None and j not in locked
            for col in range(round((x - ax) / 8), round((x - ax + w) / 8) + 1)
            for row in range(round((y - ay) / 8), round((y - ay + h) / 8) + 1)
        )

    def around(self, i, radius):
        x, y = self.rows[i][:2]
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius:
                    j = self.at.get((x + dx * 8, y + dy * 8))
                    if j is not None:
                        yield j


def empty(seed, day):
    return dict(
        seed=seed,
        day=day,
        first=day,
        version=VERSION,
        config_version=1,
        config=DEFAULT.copy(),
        territory={},
        habitat={},
        artifacts={},
        species={},
        manual={"seed": seed, "overrides": {}, "stamps": []},
        environment={},
        coverage="unknown",
    )


def artifact_kind(key):
    if "nest" in key:
        return "nest"
    if "rock" in key or key == "cut_bank":
        return "rock"
    if "tree" in key or key in ("snag", "hollow_trunk", "fallen_log"):
        return "tree"
    if "reed" in key or key == "aquatic_plants":
        return "reed"
    if "grass" in key or "fern" in key:
        return "grass"
    if "scrub" in key:
        return "shrub"
    if "path" in key or key == "bare_soil":
        return "path"
    return "perch"


def artifact(state, i, asset, owner, day, source="simulation"):
    kind = artifact_kind(asset)
    mature = source in ("migration", "native")
    return dict(
        artifact_id=f"{day}:{i}",
        artifact_type=kind,
        asset_variant=asset,
        position=i,
        origin_species_id=owner,
        associated_species_id=owner,
        created_at=day,
        last_active_at=day,
        last_updated_at=day,
        condition=1.0 if mature else 0.42,
        environmental_suitability=1.0,
        lifecycle_state="active" if mature else "emerging",
        decay_rate=state["config"][kind + ".decay"],
        growth_rate=state["config"][kind + ".growth"],
        generation_source=source,
        is_protected=False,
        overrides={},
        idle=0,
    )


def tree_choices(habitat, floor, near, bank):
    """Same habitat, edge, farm and bank preferences as art_v25/planting.js."""
    if floor not in SOIL or floor == "gravel_bar" and habitat != "riverbank":
        return ()
    edge = floor == "short_grass" or "short_grass" in near
    farm = near.intersection(("paddy", "paddy_bund"))
    if habitat in WET:
        return ("willow",) if bank else ()
    if habitat == "pine":
        return (
            ("red_pine", "juniper", "conifer")
            if edge
            else ("fir", "larch", "conifer", "red_pine")
        )
    if habitat == "broadleaf":
        if edge:
            return ("maple", "birch", "broadleaf", "zelkova")
        return ("broadleaf", "evergreen", "birch", "zelkova", "maple", "camellia")
    if habitat == "grove":
        if bank:
            return ("willow", "cherry")
        if farm:
            return ("fruit", "persimmon", "cherry")
        if edge:
            return ("cherry", "magnolia", "persimmon", "fruit", "maple", "camellia")
        return ("zelkova", "broadleaf", "birch", "maple", "cherry", "evergreen")
    if habitat == "village":
        if farm:
            return ("fruit", "persimmon", "zelkova")
        if "stone_paving" in near:
            return ("ginkgo", "magnolia", "juniper", "zelkova")
        return ("fruit", "persimmon", "magnolia", "camellia", "ginkgo", "cherry")
    if habitat == "stone" and floor == "short_grass":
        return ("ginkgo", "zelkova", "juniper")
    if habitat == "understory":
        return ("camellia", "maple", "evergreen")
    if habitat == "meadow" and (
        farm or near.intersection(("leaf_litter", "needle_floor"))
    ):
        return ("fruit", "persimmon", "zelkova")
    return ()


class Planting:
    """Resolve daily growth against the same frozen palette used to draw the map."""

    def __init__(self, s, g, locked, zones):
        self.g, self.locked = g, locked
        self.habitats, self.zones = s["habitat"], zones
        # Old snapshots must replay with their original site density and no
        # age limit until the recorded configuration change takes effect.
        self.site_ratio = s["config"].get("tree_site_ratio", 0.95)
        self.max_days = s["config"].get("tree_max_days", 0)
        self.resting = set()
        self.painted = {}
        self.trees = [
            (*g.rows[o["position"]][:2], o["asset_variant"])
            for o in s["artifacts"].values()
            if o["asset_variant"].endswith("_tree")
            and o["lifecycle_state"] != "removed"
        ]
        for mark in sorted(s["manual"]["stamps"], key=lambda p: p["y"]):
            x, y, key = mark["x"], mark["y"], mark["key"]
            if key.endswith("_tree"):
                self.trees.append((x, y, key))
            art = ASSET_DATA[key]
            if art["category"] != "바닥" and key not in ("paddy_bund", "water_edge"):
                continue
            ax, ay = art["anchor"]
            w, h = art["size"]
            for px in range(math.ceil((x - ax) / 8) * 8, x - ax + w, 8):
                for py in range(math.ceil((y - ay) / 8) * 8, y - ay + h, 8):
                    if (px, py) in g.at:
                        self.painted[g.at[px, py]] = key

    def floor(self, i):
        h = self.zones.get(i, self.habitats.get(str(i), self.g.rows[i][4]))
        return self.painted.get(i) or self.g.floor(i, h)

    def candidates(self, i, habitat):
        near, bank, wet_roots = set(), False, 0
        for j in self.g.around(i, 5):
            if i == j:
                continue
            floor = self.floor(j)
            d = self.g.distance(i, j)
            if floor in WATER:
                bank = True
                wet_roots += d <= math.sqrt(2)
            if d <= 3:
                near.add(floor)
        if wet_roots >= 4:
            return []
        return [
            name + "_tree" for name in tree_choices(habitat, self.floor(i), near, bank)
        ]

    def choose(self, i, habitat, species=None):
        g = self.g
        floor = self.floor(i)
        if floor not in SOIL and floor != "stone_paving":
            return None
        v = noise(i, 31, g.seed)
        variants = VARIANTS[habitat]
        if species in NESTS and v < 0.12:
            asset = NESTS[species]
        elif floor == "stone_paving":
            asset = "crevice_rock"
        else:
            asset = variants[int(v * len(variants))]
        if asset != "tree":
            return asset if g.fits(i, asset, self.locked) else None
        return self.choose_tree(i, habitat)

    def tree_site(self, i):
        # Use the same draw for a site on every tick. Retrying daily would
        # eventually fill the gaps, and suitability also serves existing trees.
        x, y = self.g.rows[i][:2]
        return noise(x, y, self.g.seed ^ key_seed("sapling")) < self.site_ratio

    def choose_tree(self, i, habitat):
        if i in self.resting or not self.tree_site(i):
            return None
        g = self.g
        x, y = g.rows[i][:2]
        scores = {}
        for index, key in enumerate(self.candidates(i, habitat)):
            if not g.fits(i, key, self.locked, scale=TREE_SCALE):
                continue
            score = noise(x + 53 * index, y - 17 * index, g.seed ^ 0x2B7F)
            for tx, ty, other in self.trees:
                d2 = (x - tx) ** 2 + (y - ty) ** 2
                if key == other and d2 < 164**2:
                    score -= 2 - d2 / 164**2
            scores[key] = score
        if not scores:
            return None
        key = max(scores, key=scores.get)
        self.trees.append((x, y, key))
        return key

    def fading_condition(self, obj, day):
        """Calendar age, independent of whether the camera was online."""
        if not self.max_days:
            return None
        i = obj["position"]
        x, y = self.g.rows[i][:2]
        low = max(1, self.max_days * 2 // 3)
        lifetime = low + int(
            noise(x, y, self.g.seed ^ 0x59A1) * (self.max_days - low + 1)
        )
        remaining = lifetime - (day - obj["created_at"])
        # Retire trees on newly excluded sites gradually, leaving the previous
        # day's frame and the other species' ownership untouched.
        if not self.tree_site(i):
            remaining = min(remaining, obj.get("retiring", TREE_FADE_DAYS))
            obj["retiring"] = remaining - 1
        else:
            obj.pop("retiring", None)
        if remaining > TREE_FADE_DAYS:
            return None
        return min(obj["condition"], max(0, remaining) / (TREE_FADE_DAYS + 1))

    def renew(self, s, owners, occupied, day, emit):
        """Rest vacated sites, then let native trees return to unclaimed land."""
        latest = {}
        for obj in s["artifacts"].values():
            if obj["lifecycle_state"] != "removed" or not obj["asset_variant"].endswith(
                "_tree"
            ):
                continue
            i = obj["position"]
            if i not in latest or obj["last_updated_at"] > latest[i]["last_updated_at"]:
                latest[i] = obj
        for i, obj in sorted(latest.items()):
            if day - obj["last_updated_at"] < TREE_GAP_DAYS:
                self.resting.add(i)
                continue
            if (
                obj["generation_source"] != "native"
                or owners[i] is not None
                or i in self.locked
                or i in occupied
                or not self.tree_site(i)
                or any(j in occupied for j in self.g.around(i, 3))
            ):
                continue
            habitat = self.habitats.get(str(i), self.g.rows[i][4])
            key = self.choose_tree(i, habitat)
            if key:
                tree = artifact(s, i, key, None, day, "native")
                s["artifacts"][tree["artifact_id"]] = tree
                occupied.add(i)
                emit("ARTIFACT_CREATED", None, tree["artifact_id"])


def plant_native(s, g):
    """Sparse starter vegetation without species, ownership or simulated visits."""
    locked = {i for i, row in enumerate(g.rows) if row[6]}
    plants = Planting(s, g, locked, {})
    occupied = set()
    for i, row in enumerate(g.rows):
        density = 0.075 if row[4] in FOREST else 0.026
        if (
            noise(i, 157, g.seed) >= density
            or i in occupied
            or g.bowl[i] >= 0.68
            or row[2]
        ):
            continue
        asset = plants.choose(i, row[4])
        if asset:
            obj = artifact(s, i, asset, None, s["day"], "native")
            s["artifacts"][obj["artifact_id"]] = obj
            occupied.update(g.around(i, 5))


def colony(i):
    return dict(
        origin_centroid=i,
        adaptive_centroid=i,
        geometric_centroid=None,
        power=0.0,
        target=0,
        actual=0,
        area_error=0,
        preferred_angle=None,
        sector=0.0,
        candidate=None,
        persistence=0,
        settled=False,
    )


def evolve(s, g, day, counts, coverage, weather, emit):
    c = s["config"]
    elapsed = day - s["day"]
    if elapsed != 1:
        raise ValueError("ticks must be consecutive")
    running = coverage == "online"
    s.update(day=day, coverage=coverage, environment=weather)
    colonies, tiles, habitats, objects = (
        s[k] for k in ("species", "territory", "habitat", "artifacts")
    )
    # String keys survive JSON round trips. Dense indices are transient accelerators.
    owners = [None] * len(g.rows)
    held = defaultdict(set)
    for k, (owner, _, _) in tiles.items():
        if owner:
            i = int(k)
            owners[i] = owner
            held[owner].add(i)
    locked = {i for i, r in enumerate(g.rows) if r[6]}
    manual_habitat = {}
    for pos, kind in s["manual"].get("zones", {}).items():
        i = g.at.get(tuple(map(int, pos.split(","))))
        if i is not None:
            locked.add(i)
            if kind != "locked":
                manual_habitat[i] = kind
    for mark in s["manual"].get("stamps", []):
        i = g.at.get((round(mark["x"] / 8) * 8, round(mark["y"] / 8) * 8))
        if i is not None:
            locked.add(i)
    prefs = {}
    for key in sorted(set(colonies) | set(counts)):
        record = HABITATS["species"][key]
        roll = noise(key_seed(key), 67, g.seed)
        alternatives = record["alternatives"]
        prob = c["primary_probability"]
        pref = record["primary"]
        if g.seed and alternatives and roll >= prob:
            pref = alternatives[
                min(
                    len(alternatives) - 1,
                    int((roll - prob) / (1 - prob) * len(alternatives)),
                )
            ]
        prefs[key] = s["manual"]["overrides"].get(key, pref)
    # Freeze the attraction field before changing habitat, occupancy or artifacts.
    influence = defaultdict(float)
    for obj in objects.values():
        if obj["lifecycle_state"] == "removed":
            continue
        i = obj["position"]
        kind = obj["artifact_type"]
        for j in g.around(i, c["artifact_radius"]):
            influence[j, kind] += (
                obj["condition"]
                * (1 - g.distance(i, j) / c["artifact_radius"]) ** c["artifact_falloff"]
            )
    old_owner = owners.copy()

    def field(key, i):
        pref = prefs[key]
        row = g.rows[i]
        natural = (
            1.0
            if row[4] == pref
            else 0.65
            if pref in FOREST and row[4] in FOREST
            else 0.25
        )
        natural *= max(0.5, 1 - g.slope[i])
        wet = row[3] if pref in WET else 1 - row[3]
        habitat = manual_habitat.get(i, habitats.get(str(i), row[4]))
        kind = artifact_kind(PLANTS[pref])
        return (
            natural * c["attraction_weight"]
            + wet * c["hydrology_weight"]
            + (habitat == pref) * c["habitat_weight"]
            + min(c["max_influence"], influence.get((i, kind), 0))
            * c["artifact_weight"]
        )

    for key in sorted(prefs):
        first = key not in colonies
        if first or colonies[key]["origin_centroid"] is None:
            centers = [
                v["adaptive_centroid"]
                for v in colonies.values()
                if v["adaptive_centroid"] is not None
            ]
            salt = key_seed(key)

            def settle(i):
                spacing = min((g.distance(i, j) for j in centers), default=100)
                return (
                    field(key, i)
                    + min(1, spacing / max(1, c["minimum_centroid_distance"])) * 2
                    + (owners[i] is None) * 2
                    + noise(i, salt, g.seed) * 0.65
                )

            # Seed-stratified candidates; fall back on all land on tiny maps.
            candidates = [
                i
                for i in range(len(owners))
                if i not in locked and (i + salt) % 13 == 0
            ]
            options = candidates or [i for i in range(len(owners)) if i not in locked]
            i = max(
                [j for j in options if owners[j] is None] or options,
                key=settle,
                default=None,
            )
            if first:
                colonies[key] = colony(i)
                emit("SPECIES_FIRST_OBSERVED", key, i)
            elif i is not None:
                colonies[key].update(origin_centroid=i, adaptive_centroid=i)
            if i is not None:
                emit("CENTROID_CREATED", key, i)
        st = colonies[key]
        st["power"] = round(
            st["power"] * (2 ** (-1 / c["half_life"]) if running else 1)
            + counts.get(key, 0),
            10,
        )
    total = sum(st["power"] for st in colonies.values())
    den = max(
        total + c["unoccupied_score"],
        total / max(0.000001, 1 - c["minimum_unoccupied"]),
    )
    free = len(owners) - len(locked)
    tick = (day - s["first"]) % c["tick_interval"] == 0
    for key, st in sorted(colonies.items()):
        goal = round(free * st["power"] / den)
        st["target"] = goal if goal >= c["minimum_size"] else 0
        center = st["adaptive_centroid"]
        if center is None:
            continue

        def quality(i):
            neighbours = g.near[i]
            support = sum(old_owner[j] == key for j in neighbours) / 4
            competition = sum(old_owner[j] not in (key, None) for j in neighbours) / 4
            return (
                field(key, i)
                + support * 0.18
                - competition * 0.2
                - c["origin_attraction"]
                * min(1, g.distance(i, st["origin_centroid"]) / 35)
                - c["centroid_inertia"]
                * g.distance(i, center)
                / max(1, c["search_radius"])
            )

        if tick and held[key] and st["target"] and c["mobility"]:
            radius = c["search_radius"]
            options = [
                j
                for j in g.around(center, radius)
                if j not in locked and old_owner[j] in (None, key)
            ]
            destination = max(options, key=quality, default=center)
            steps = [
                j
                for j in options
                if g.distance(j, center) <= c["max_movement"]
                and g.distance(j, destination) < g.distance(center, destination)
            ]
            winner = max(
                steps,
                key=lambda j: quality(j) - 0.1 * g.distance(j, destination),
                default=center,
            )
            gain = quality(winner) - quality(center)
            # A shift in visit scores or neighbouring ownership alone is insufficient.
            environmental_gain = field(key, winner) - field(key, center)
            # Include physically available cells irrespective of their current owner.
            signature = round(
                sum(
                    field(key, j) * (1 + g.random[j])
                    for j in g.around(center, radius)
                    if j not in locked
                ),
                5,
            )
            previous = st.get("field_signature", signature)
            changed_environment = signature != previous or (
                winner == st["candidate"] and st["persistence"] > 0
            )
            st["field_signature"] = signature
            if (
                changed_environment
                and winner != center
                and environmental_gain > 0
                and gain * c["mobility"] >= c["improvement_threshold"]
            ):
                st["persistence"] = (
                    st["persistence"] + 1 if winner == st["candidate"] else 1
                )
                st["candidate"] = winner
                if st["persistence"] >= c["relocation_grace"]:
                    st["adaptive_centroid"] = winner
                    emit("CENTROID_MOVED", key, [center, winner, round(gain, 5)])
                    center = winner
                    st.update(candidate=None, persistence=0)
            else:
                st.update(candidate=None, persistence=0)
        old = st["preferred_angle"]
        direction = g.angle[center] if old is None else old
        drift = angle_delta(g.angle[center], direction) * (1 - c["angular_inertia"])
        st["preferred_angle"] = direction + max(
            -c["angular_drift"], min(c["angular_drift"], drift)
        )
    for key, st in sorted(colonies.items()):
        a = st["preferred_angle"]
        if a is None:
            continue
        spacing = min(
            (
                abs(angle_delta(a, v["preferred_angle"]))
                for k, v in colonies.items()
                if k != key and v["target"] and v["preferred_angle"] is not None
            ),
            default=math.tau,
        )
        sector = min(
            math.pi,
            max(
                0.04,
                (
                    math.pi * (st["target"] + len(held[key])) / max(1, free)
                    + spacing * 0.5
                )
                / 2,
            ),
        )
        radial = [round(a, 6), round(sector, 6)]
        if radial != st.get("radial"):
            st["radial"] = radial
            emit("RADIAL_PREFERENCE_CHANGED", key, radial)
        st["sector"] = sector

    def score(key, i):
        st = colonies[key]
        near = g.near[i]
        adj = sum(owners[j] == key for j in near) / 4
        rivals = sum(owners[j] not in (None, key) for j in near) / 4
        bend = (g.contour[i] - 0.5) * c["irregularity"]
        offset = abs(angle_delta(g.angle[i] + bend, st["preferred_angle"]))
        radial = math.exp(-max(0, offset - st["sector"]) / c["sector_softness"])
        demand = max(-1, min(1, (st["target"] - len(held[key])) / max(1, st["target"])))
        inertia = 0 if owners[i] != key else min(1, (day - tiles[str(i)][1]) / 14)
        return (
            c["centroid_weight"] / (1 + g.distance(st["adaptive_centroid"], i) / 12)
            + c["connectivity"] * adj
            + c["directional_growth"] * field(key, i)
            + c["ownership_inertia"] * inertia
            + c["area_demand"] * demand
            + c["radial_weight"] * c["radial_bias"] * radial
            + c["radial_connectivity"] * g.bowl[i]
            + c["noise_weight"] * g.contour[i]
            - c["competition"] * rivals
            + (owners[i] is None) * c["unoccupied_preference"]
        )

    def detachable(i, key):
        neighbours = [j for j in g.near[i] if owners[j] == key]
        if len(neighbours) == 4:
            return False
        if len(neighbours) <= 1:
            return True
        # A local path certifies that removal cannot split the component.
        allowed = {j for j in g.around(i, 2) if j != i and owners[j] == key}
        seen = {neighbours[0]}
        stack = list(seen)
        while stack:
            for j in g.near[stack.pop()]:
                if j in allowed and j not in seen:
                    seen.add(j)
                    stack.append(j)
        return all(j in seen for j in neighbours)

    changes = defaultdict(list)
    touched = set()

    def assign(i, new):
        old = owners[i]
        if old:
            held[old].remove(i)
        if new:
            held[new].add(i)
        owners[i] = new
        previous = old or tiles.get(str(i), [None, 0, None])[2]
        tiles[str(i)] = [new, day, previous]
        kind = (
            "TERRITORY_TRANSFERRED"
            if old and new
            else "TERRITORY_EXPANDED"
            if new
            else "TERRITORY_CONTRACTED"
        )
        changes[kind, new or old].append([i, old, new])
        touched.add(i)

    keys = sorted(colonies)
    if keys:
        keys = keys[day % len(keys) :] + keys[: day % len(keys)]
    remaining = c["change_budget"]
    demand = {key: abs(colonies[key]["target"] - len(held[key])) for key in keys}
    outstanding = sum(demand.values())
    occupied_count = sum(map(len, held.values()))
    cap = int(free * (1 - c["minimum_unoccupied"]))
    for index, key in enumerate(keys if tick else []):
        st = colonies[key]
        diff = st["target"] - len(held[key])
        weight = demand[key] / max(1, outstanding)
        outstanding -= demand[key]
        if (
            not diff
            or not remaining
            or (not running and (diff < 0 or not counts.get(key)))
        ):
            continue
        limit = min(
            remaining,
            max(1, round(remaining * weight)),
            math.ceil(abs(diff) * c["smoothing"]),
        )
        if diff < 0:
            border = [
                i
                for i in held[key]
                if i not in locked
                and (len(g.near[i]) < 4 or any(owners[j] != key for j in g.near[i]))
            ]
            for i in sorted(border, key=lambda j: (score(key, j), j)):
                if limit and i not in touched and detachable(i, key):
                    assign(i, None)
                    limit -= 1
                    remaining -= 1
                    occupied_count -= 1
            continue
        if not held[key]:
            if occupied_count >= cap:
                continue
            center = st["adaptive_centroid"]
            origin = st["origin_centroid"]
            options = (
                i
                for i in range(len(owners))
                if i not in locked and owners[i] is None and i not in touched
            )

            def resettle(i):
                dist = (
                    g.distance(i, center) * (1 - c["return_preference"])
                    + g.distance(i, origin) * c["return_preference"]
                )
                return score(key, i) - dist * (0.2 + c["recolonization"])

            i = (
                center
                if owners[center] is None
                and center not in locked
                and center not in touched
                else max(options, key=resettle, default=None)
            )
            if i is None:
                continue
            if st["settled"]:
                emit("SPECIES_RECOLONIZED", key, i)
                if i != center:
                    emit(
                        "CENTROID_RELOCATED",
                        key,
                        {"retained_anchor": center, "settlement": i},
                    )
            assign(i, key)
            remaining -= 1
            limit -= 1
            occupied_count += 1
            st["settled"] = True
        frontier = {
            j
            for i in held[key]
            for j in g.near[i]
            if owners[j] != key and j not in locked and j not in touched
        }
        # Rank one boundary generation per tick. Subsequent days grow the next ring.
        for i in sorted(frontier, key=lambda j: (-score(key, j), j)):
            if not limit:
                break
            defender = owners[i]
            if defender is None and occupied_count >= cap:
                continue
            if defender and (
                not running
                or len(held[defender]) <= colonies[defender]["target"]
                or score(key, i) <= score(defender, i)
                or not detachable(i, defender)
            ):
                continue
            assign(i, key)
            limit -= 1
            remaining -= 1
            occupied_count += int(defender is None)
    for (kind, key), delta in changes.items():
        emit(kind, key, delta)
    for key, st in colonies.items():
        land = held[key]
        if st["actual"] and not land:
            emit("TERRITORY_ABANDONED", key, st["adaptive_centroid"])
        st["actual"] = len(land)
        st["area_error"] = len(land) - st["target"]
        st["geometric_centroid"] = (
            [sum(g.rows[i][d] for i in land) / len(land) for d in (0, 1)]
            if land
            else None
        )
    transitions = []
    # Journals without the new stream metadata continue their original
    # generator so past worlds remain reproducible under world_admin replay.
    plants = Planting(s, g, locked, manual_habitat) if "stream" in s else None
    occupied_objects = {
        a["position"] for a in objects.values() if a["lifecycle_state"] != "removed"
    }
    if plants and plants.max_days and c["tree.enabled"]:
        plants.renew(s, owners, occupied_objects, day, emit)
    for key in sorted(colonies):
        pref = prefs[key]
        for i in sorted(held[key]):
            if i in locked:
                continue
            row = g.rows[i]
            h = habitats.get(str(i), row[4])
            if h != pref and noise(i, day, g.seed) < c["transition_rate"]:
                if (
                    pref in WET
                    and row[3] < 0.2
                    or pref not in WET
                    and row[2] in ("open_water", "shallow_water")
                ):
                    continue
                if (
                    c["ecotone_width"]
                    and any(owners[j] != key for j in g.around(i, c["ecotone_width"]))
                    and g.random[i] < 0.65
                ):
                    continue
                habitats[str(i)] = pref
                transitions.append([i, pref])
                h = pref
            if (
                i not in occupied_objects
                and h == pref
                and g.random[i] < c["density"]
                and noise(i, day + 7, g.seed) < 0.07
                and row[2] != "open_water"
                and g.bowl[i] < 0.68
                and row[5] > 0.10
                and not any(
                    j in occupied_objects or j in locked for j in g.around(i, 3)
                )
            ):
                if plants:
                    asset = plants.choose(i, pref, key)
                    if asset is None:
                        continue
                else:
                    variants = LEGACY_VARIANTS[pref]
                    v = noise(i, 31, g.seed)
                    asset = (
                        NESTS[key]
                        if key in NESTS and v < 0.12
                        else variants[int(v * len(variants))]
                    )
                    if not g.fits(i, asset, locked):
                        continue
                obj = artifact(s, i, asset, key, day)
                objects[obj["artifact_id"]] = obj
                occupied_objects.add(i)
                emit("ARTIFACT_CREATED", key, obj["artifact_id"])
    if transitions:
        emit("HABITAT_TRANSITIONED", None, transitions)
    winter = date.fromordinal(day).month in (12, 1, 2)
    for aid, obj in objects.items():
        kind = obj["artifact_type"]
        i = obj["position"]
        old = obj["lifecycle_state"]
        rate = lambda k: obj["overrides"].get(k, c[kind + "." + k])
        if old == "removed" or obj["is_protected"] or i in locked:
            continue
        obj["associated_species_id"] = owners[i]
        if not rate("enabled"):
            continue
        owner = owners[i]
        origin = obj["origin_species_id"]
        h = habitats.get(str(i), g.rows[i][4])
        activity = min(1, colonies.get(origin, {}).get("power", 0) / 3)
        wet = g.rows[i][3]
        if kind in ("perch", "nest", "path"):
            fit = (
                0.12
                + 0.55 * activity
                + 0.2 * (owner == origin and bool(owner))
                + 0.1 * wet
            )
        elif kind == "reed":
            fit = 0.12 + 0.65 * wet + 0.2 * (h in WET)
        elif plants and obj["asset_variant"].endswith("_tree"):
            suitable = obj["asset_variant"] in plants.candidates(i, h)
            fit = 0.2 + 0.66 * suitable + 0.1 * activity
        else:
            fit = (
                0.2
                + 0.52
                * (
                    artifact_kind(PLANTS.get(h, "tall_grass")) == kind
                    or bool(plants and obj["asset_variant"] in VARIANTS.get(h, ()))
                )
                + 0.14 * (1 - wet)
                + 0.1 * activity
            )
        fit -= 0.05 * winter
        obj.update(
            environmental_suitability=round(fit, 4),
            associated_species_id=owner,
            last_updated_at=day,
            decay_rate=rate("decay"),
            growth_rate=rate("growth"),
        )
        fading = None
        if (
            plants
            and obj["asset_variant"].endswith("_tree")
            and obj["generation_source"] in ("native", "simulation")
        ):
            fading = plants.fading_condition(obj, day)
        if fading is not None:
            obj["condition"] = fading
            state = "decaying" if fading > 0 else "removed"
        elif fit >= rate("suitability"):
            obj.update(idle=0, last_active_at=day)
            recovering = old in ("decaying", "remnant", "inactive", "recovering")
            delta = (rate("recovery") if recovering else rate("growth")) * (
                c["vegetation_growth"]
                if kind in ("tree", "shrub", "reed", "grass")
                else 1
            )
            obj["condition"] = min(1, round(obj["condition"] + delta, 5))
            state = (
                "active"
                if obj["condition"] >= 0.95
                else "recovering"
                if recovering
                else "emerging"
            )
        elif running:
            obj["idle"] += 1
            state = "inactive"
            if obj["idle"] > rate("grace"):
                obj["condition"] = max(0, round(obj["condition"] - rate("decay"), 5))
                state = "remnant" if obj["condition"] <= 0.08 else "decaying"
                if state == "remnant":
                    obj["remnant_age"] = obj.get("remnant_age", 0) + 1
                    if obj["remnant_age"] > rate("remnant"):
                        state = "removed"
        else:
            continue
        if state != "remnant":
            obj.pop("remnant_age", None)
        if state != old:
            obj["lifecycle_state"] = state
            emit(
                "ARTIFACT_REMOVED"
                if state == "removed"
                else "ARTIFACT_RECOVERED"
                if state == "recovering"
                else "ARTIFACT_STATE_CHANGED",
                origin,
                [aid, old, state],
            )
