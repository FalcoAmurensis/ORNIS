"""Daily deterministic ecology. Simulation coordinates are indices into a permanent 8px grid."""

import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

from .world_config import DEFAULT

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
ASSET_DATA = json.loads((ASSETS / "world/manifest.json").read_text("utf8"))["assets"]
VARIANTS = {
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


def terrain(seed, hydrology=river):
    phase = (
        ((1664525 * seed + 1013904223) & 0xFFFFFFFF) / 4294967296 * math.tau
        if seed
        else 0
    )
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
            dx, dy = (x - 500) / 435, (y - 355) / 299
            a = math.atan2(dy, dx)
            radius = (
                1
                + 0.055 * math.sin(a * 3 + 1 + phase)
                + 0.035 * math.cos(a * 5 - 1 - phase)
                + 0.022 * math.sin(a * 9 + 2 * phase)
            )
            r = math.hypot(dx, dy) / radius
            if r >= 1 or math.hypot((x - 500) / 1.16, (y - 355) / 0.9) <= 113:
                continue
            water, moisture = hydrology(x, y, phase)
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
                else "broadleaf"
                if elevation > 0.46
                else "meadow"
            )
            rows.append([x, y, water, moisture, base, elevation, (x, y) in protected])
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
    def __init__(self, rows, seed):
        self.rows, self.seed = rows, seed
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

    def distance(self, i, j):
        a, b = self.rows[i], self.rows[j]
        return math.hypot(a[0] - b[0], a[1] - b[1]) / 8

    def fits(self, i, key, locked):
        x, y = self.rows[i][:2]
        art = ASSET_DATA[key]
        ax, ay = art["anchor"]
        w, h = art["size"]
        left, top = x - ax, y - ay
        right, bottom = left + w, top + h
        dx = 500 - max(left, min(500, right))
        dy = 355 - max(top, min(355, bottom))
        if (dx / 140) ** 2 + (dy / 109) ** 2 < 1:
            return False
        # Check every grid cell under the sprite so it cannot straddle a path or the shore.
        return all(
            (j := self.at.get((col * 8, row * 8))) is not None and j not in locked
            for col in range(round(left / 8), round(right / 8) + 1)
            for row in range(round(top / 8), round(bottom / 8) + 1)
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
        condition=1.0 if source == "migration" else 0.42,
        environmental_suitability=1.0,
        lifecycle_state="active" if source == "migration" else "emerging",
        decay_rate=state["config"][kind + ".decay"],
        growth_rate=state["config"][kind + ".growth"],
        generation_source=source,
        is_protected=False,
        overrides={},
        idle=0,
    )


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
    occupied_objects = {
        a["position"] for a in objects.values() if a["lifecycle_state"] != "removed"
    }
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
                variants = VARIANTS[pref]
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
        else:
            fit = (
                0.2
                + 0.52 * (artifact_kind(PLANTS.get(h, "tall_grass")) == kind)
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
        if fit >= rate("suitability"):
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
