"""Serve the standalone Atlas and its optional KMA relay on localhost."""

import argparse
import csv
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, unquote, urlencode, urlsplit
from urllib.request import urlopen

PAGES = Path(__file__).resolve().parents[1] / "previews"
PAGE_TEMPLATES = {
    "/": "atlas",
    "/ornis_atlas.html": "atlas",
    "/bird_asset_viewer.html": "viewer",
    "/ornis-world-assets.html": "gallery",
}
KMA = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst"
HUB = "https://apihub.kma.go.kr/api/typ01/url/sfc_nc_var.php"
KST = timezone(timedelta(hours=9))
HUB_VARS = ("ta", "ws_10m", "rn_ox")
HUB_TIMEOUT = 12
HUB_MAX_BYTES = 96 * 1024


@lru_cache(maxsize=len(set(PAGE_TEMPLATES.values())))
def packed_page(template):
    if __package__:
        from .ornis.art_v25.build import render_page
    else:
        from ornis.art_v25.build import render_page

    return render_page(template).encode("utf-8")


def widget_key(path):
    # The widget is JavaScript. Recognise its one literal declaration without
    # evaluating the file or extracting any of its other settings.
    declaration = re.compile(
        r"""^\s*(?:const|let|var)\s+KMA_API_KEY\s*=\s*(["'])([^"'\\\s]+)\1\s*;?\s*(?://.*)?$"""
    )
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            match = declaration.fullmatch(line.rstrip("\r\n"))
            if match:
                return match[2]
    raise ValueError("The widget config has no KMA_API_KEY string literal")


def grid_center(nx, ny):
    """Inverse of KMA's 5 km DFS Lambert conformal conic projection."""
    radius = 6371.00877 / 5
    lat1, lat2, lat0 = map(math.radians, (30, 60, 38))

    def tangent(lat):
        return math.tan(math.pi / 4 + lat / 2)

    n = math.log(math.cos(lat1) / math.cos(lat2)) / math.log(
        tangent(lat2) / tangent(lat1)
    )
    scale = radius * math.cos(lat1) * tangent(lat1) ** n / n
    dx = nx - 43
    dy = scale / tangent(lat0) ** n - (ny - 136)
    lat = 2 * math.atan((scale / math.hypot(dx, dy)) ** (1 / n)) - math.pi / 2
    lon = 126 + math.degrees(math.atan2(dx, dy) / n)
    return round(math.degrees(lat), 6), round(lon, 6)


def parse_hub(text, start, end, nx, ny):
    """Read the point CSV in requested observation order, keeping one complete minute."""
    order = [0, 1, 2, 3]
    width = 4
    timestamp_names = {"tm", "time", "tm_ks", "yyyymmddhhmm", "yyyymmddhhmi"}
    recognised = False
    latest = None
    for raw in text.lstrip("\ufeff").splitlines():
        line = raw.strip()
        if not line:
            continue
        if re.match(r"(?:#\s*)?(?:error\b|오류|에러)", line, re.IGNORECASE):
            raise ValueError("KMA reported an upstream error")
        if line.startswith(("#START7777", "#END7777")):
            recognised = True
            continue
        comment = line.startswith("#")
        fields = next(csv.reader([line.lstrip("#").strip()], skipinitialspace=True))
        fields = [field.strip() for field in fields]
        while fields and not fields[-1]:
            fields.pop()
        # API Hub also emits a footer with a literal TM in the timestamp field
        # and -999.0 in every observation column.
        if (
            len(fields) == 4
            and fields[0].upper() == "TM"
            and all(re.fullmatch(r"-999(?:\.0+)?", v) for v in fields[1:])
        ):
            recognised = True
            continue
        names = [re.split(r"[\s(\[]", field.lower(), maxsplit=1)[0] for field in fields]
        stamps = [i for i, name in enumerate(names) if name in timestamp_names]
        if stamps and len(fields) > 1:
            if len(stamps) != 1 or any(names.count(name) != 1 for name in HUB_VARS):
                raise ValueError("Unexpected KMA CSV header")
            order = [stamps[0], *(names.index(name) for name in HUB_VARS)]
            width = len(names)
            recognised = True
            continue
        if comment or not fields or len(fields) <= order[0]:
            continue
        stamp = fields[order[0]]
        if not re.fullmatch(r"\d{12}", stamp):
            continue
        recognised = True
        if len(fields) != width:
            continue
        temp, wind, precip = (fields[index] for index in order[1:])
        try:
            when = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=KST)
            temp, wind, precip = map(float, (temp, wind, precip))
        except ValueError:
            continue
        # Missing data use negative sentinels. Negative temperatures themselves
        # are valid. Do not promote missing precipitation to a dry observation.
        if not (
            start <= when <= end
            and -80 < temp < 65
            and 0 <= wind <= 150
            and precip in (0, 1, 10)
        ):
            continue
        millis = int(when.timestamp()) * 1000
        if latest is None or latest["observedAt"] < millis:
            latest = {
                "kind": "wet" if precip else "dry",
                "tempC": temp,
                "windMps": wind,
                "observedAt": millis,
                "nx": nx,
                "ny": ny,
            }
    if not recognised:
        raise ValueError("Unexpected KMA observation response")
    return latest


def hub_observation(params, secret, now=None):
    now = now or datetime.now(KST)
    start = datetime.strptime(
        params["base_date"] + params["base_time"], "%Y%m%d%H%M"
    ).replace(tzinfo=KST)
    if start > now or now - start >= timedelta(hours=3):
        return None
    end = min(start + timedelta(minutes=59), now)
    nx, ny = int(params["nx"]), int(params["ny"])
    lat, lon = grid_center(nx, ny)
    query = {
        "tm1": start.strftime("%Y%m%d%H%M"),
        "tm2": end.strftime("%Y%m%d%H%M"),
        "lat": lat,
        "lon": lon,
        "obs": ",".join(HUB_VARS),
        "itv": 10,
        "help": 0,
        "authKey": secret,
    }
    with urlopen(HUB + "?" + urlencode(query), timeout=HUB_TIMEOUT) as response:
        body = response.read(HUB_MAX_BYTES + 1)
    if len(body) > HUB_MAX_BYTES:
        raise ValueError("Unexpected KMA response size")
    return parse_hub(body.decode("utf-8-sig", errors="replace"), start, end, nx, ny)


def observation_params(query):
    data = parse_qs(query, strict_parsing=True)
    if set(data) != {"base_date", "base_time", "nx", "ny"} or any(
        len(v) != 1 for v in data.values()
    ):
        raise ValueError("Unexpected parameters")
    p = {k: v[0] for k, v in data.items()}
    if not re.fullmatch(r"\d{8}", p["base_date"]) or not re.fullmatch(
        r"\d{2}00", p["base_time"]
    ):
        raise ValueError("Invalid observation hour")
    datetime.strptime(p["base_date"] + p["base_time"], "%Y%m%d%H%M")
    if not (1 <= int(p["nx"]) <= 149 and 1 <= int(p["ny"]) <= 253):
        raise ValueError("Invalid observation grid")
    return p


class AtlasHandler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        # The incoming URL is untrusted and may include a mistakenly pasted key.
        self.log_message("HTTP %s", code)

    def reply(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # The client navigated away after the response had been prepared.
            return

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path.startswith("/api/world/") and hasattr(self.server, "world"):
            world_request(self, url, True)
        else:
            self.send_error(404)

    def do_GET(self):
        url = urlsplit(self.path)
        host = self.headers.get("Host", "")
        port = self.server.server_port
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self.send_error(403)
            return
        if url.path in PAGE_TEMPLATES:
            page = PAGES / (url.path.lstrip("/") or "ornis_atlas.html")
            body = page.read_bytes() if page.is_file() else packed_page(PAGE_TEMPLATES[url.path])
            self.reply(200, body, "text/html; charset=utf-8")
            return
        if url.path.startswith("/api/world/") and hasattr(self.server, "world"):
            world_request(self, url, False)
            return
        if url.path != "/api/ornis/kma":
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        fetch_site = self.headers.get("Sec-Fetch-Site")
        if (origin is not None and origin != f"http://{host}") or fetch_site not in {
            None,
            "same-origin",
            "none",
        }:
            self.send_error(403)
            return
        code, data = weather_observation(url.query, getattr(self.server, "hub_key", ""))
        if code == 200:
            self.reply(code, json.dumps(data).encode(), "application/json")
        else:
            self.send_error(code, data["error"])


def weather_observation(query, hub_key=""):
    try:
        params = observation_params(query)
    except ValueError:
        return 400, {"error": "Invalid observation parameters"}
    try:
        if hub_key:
            return 200, {"observation": hub_observation(params, hub_key)}
        portal_key = os.environ.get("KMA_SERVICE_KEY", "").strip()
        if not portal_key:
            return 503, {"error": "KMA credentials are unset"}
        params.update(
            serviceKey=unquote(portal_key),
            pageNo=1,
            numOfRows=50,
            dataType="JSON",
        )
        with urlopen(KMA + "?" + urlencode(params), timeout=8) as response:
            return 200, json.load(response)
    except TimeoutError:
        return 504, {"error": "KMA observation timed out"}
    except URLError as err:
        if isinstance(err.reason, TimeoutError):
            return 504, {"error": "KMA observation timed out"}
    except (ValueError, OSError):
        pass
    return 502, {"error": "KMA observation unavailable"}


if __package__:
    from .ornis.world_service import worker, world_request
    from .ornis.world_store import WorldStore
else:
    from ornis.world_service import worker, world_request
    from ornis.world_store import WorldStore


if __name__ == "__main__":
    import threading
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument(
        "--widget-config",
        type=Path,
        help="Widget script containing the KMA_API_KEY literal for KMA API Hub.",
    )
    cli.add_argument("--world-db", type=Path, default=PAGES.parents[1] / "workspace/atlas/world.sqlite")
    cli.add_argument("--birdcam-db", type=Path, help="Optional read-only BirdCam observation database")
    cli.add_argument("--init-seed", type=int, help="Create an empty world if the database is new")
    args = cli.parse_args()
    try:
        key = (
            widget_key(args.widget_config)
            if args.widget_config
            else os.environ.get("KMA_API_KEY", "").strip()
        )
    except (OSError, ValueError):
        cli.error("Cannot read a KMA_API_KEY literal from the specified widget config")
    with ThreadingHTTPServer(("127.0.0.1", args.port), AtlasHandler) as server:
        server.world = WorldStore(args.world_db)
        if args.init_seed is not None and not server.world.info():
            server.world.create(args.init_seed, datetime.now(KST).date().toordinal()-1)
        stop = threading.Event()
        clock = threading.Thread(target=worker, args=(server.world, stop, args.birdcam_db), daemon=True)
        clock.start()
        server.hub_key = key
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            clock.join()
