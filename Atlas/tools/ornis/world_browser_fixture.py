"""Disposable localhost fixture for check_world_browser.cjs."""

import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from ..serve_ornis_atlas import AtlasHandler
from .check_world_year import START, visits
from .world_store import WorldStore


class QuietHandler(AtlasHandler):
    def log_request(self, *args):
        pass


def serve(path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    server.world = WorldStore(path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        first = serve(Path(tmp) / "migration.sqlite")
        print(f"http://127.0.0.1:{first.server_port}", flush=True)
        if sys.stdin.readline().strip() == "year":
            second = serve(Path(tmp) / "year.sqlite")
            s = second.world
            s.create(802, START)
            s.change("config", {"snapshot_interval": 7})
            s.change(
                "manual",
                {
                    "seed": 802,
                    "overrides": {},
                    "stamps": [{"key": "crevice_rock", "x": 760, "y": 380}],
                },
            )
            s.observe([v for n in range(1, 366) for v in visits(n)])
            for n in range(1, 366):
                s.conditions(
                    START + n,
                    "offline"
                    if 100 <= n <= 124
                    else "unknown"
                    if 125 <= n <= 135
                    else "online",
                    {},
                )
            s.advance(START + 189)
            s.change("config", {"transition_rate": 0.17})
            s.advance(START + 365)
            print(f"http://127.0.0.1:{second.server_port}", flush=True)
            sys.stdin.readline()
            second.shutdown()
            second.server_close()
        first.shutdown()
        first.server_close()
