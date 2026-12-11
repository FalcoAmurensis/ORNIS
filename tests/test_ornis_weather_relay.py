"""KMA transport is mocked, including when exercising the localhost HTTP handler."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr
from datetime import datetime
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import ClassVar
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

from Atlas.tools import serve_ornis_atlas as relay


class HubDataTests(unittest.TestCase):
    start = datetime(2026, 12, 10, 0, 0, tzinfo=relay.KST)
    end = start.replace(minute=37)
    query: ClassVar[dict] = {
        "base_date": "20261210",
        "base_time": "0000",
        "nx": "60",
        "ny": "127",
    }

    def parse(self, body):
        return relay.parse_hub(body, self.start, self.end, 60, 127)

    def test_one_complete_latest_row_and_kst_midnight(self):
        text = """#START7777
# TM(KST),RN_OX,TA(degC),WS_10M(m/s),
202612100030,0,-99.9,4.1,
202612100020,1,-9,1.4,
202612100010,0,-0.6,2.0,
202612100031,-99,15,5,
202612100032,1,2,-999,
202612100033,,0,0,
202612100034,0,nan,0,
202613100030,0,12,0,
202612100040,0,17,0,
202612092350,0,15.9,1,
#END7777"""
        self.assertEqual(
            self.parse(text),
            {
                "kind": "wet",
                "tempC": -9,
                "windMps": 1.4,
                "observedAt": int(self.start.replace(minute=20).timestamp()) * 1000,
                "nx": 60,
                "ny": 127,
            },
        )

    def test_positional_csv_ignores_invalid_values(self):
        self.assertEqual(self.parse("\ufeff202612100000, -5, 0, 0,\r\n")["kind"], "dry")
        self.assertIsNone(self.parse("#START7777\n#END7777"))
        self.assertIsNone(self.parse("202612100000,-4,0,-99.9"))
        self.assertIsNone(self.parse("202612100000,-4,0,"))
        self.assertIsNone(self.parse("202612100000,12,1,0,25"))
        self.assertIsNone(self.parse("202612100000,-1,inf,1"))
        with self.assertRaises(ValueError):
            self.parse("# TM, TA, VN, RN_OX\n202612100000,1,2,0")
        with self.assertRaises(ValueError):
            self.parse("<error>denied</error>")
        with self.assertRaises(ValueError):
            self.parse("#START7777\n#ERROR: invalid request\n#END7777")

    def test_live_format_missing_data_footer(self):
        footer = "TM, -999.0, -999.0, -999.0"
        self.assertIsNone(
            self.parse("202612100030, -999.0, -999.0, -999.0\r\n" + footer)
        )
        self.assertEqual(
            self.parse("202612100030,-3.6,2.1,0\r\n" + footer)["kind"], "dry"
        )

    def test_upstream_request_dimensions_and_time_limit(self):
        with patch.object(
            relay, "urlopen", return_value=io.BytesIO(b"202612100020,-3,1,1")
        ) as fopen:
            result = relay.hub_observation(self.query, "mock+token", self.end)
        (url,) = fopen.call_args.args
        self.assertEqual(fopen.call_args.kwargs["timeout"], relay.HUB_TIMEOUT)
        self.assertEqual(url.split("?")[0], relay.HUB)
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(
            query,
            {
                "tm1": ["202612100000"],
                "tm2": ["202612100037"],
                "obs": ["ta,ws_10m,rn_ox"],
                "itv": ["10"],
                "help": ["0"],
                "lat": ["37.579871"],
                "lon": ["126.989352"],
                "authKey": ["mock+token"],
            },
        )
        self.assertEqual((result["tempC"], result["kind"]), (-3, "wet"))
        self.assertEqual(relay.grid_center(43, 136), (38, 126))
        with patch.object(relay, "urlopen") as fopen:
            for date in ("20261209", "20261211", "99991231"):
                self.assertIsNone(
                    relay.hub_observation(
                        self.query | {"base_date": date}, "test", self.end
                    )
                )
            fopen.assert_not_called()

    def test_script_is_text_only_and_uses_named_literal(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "widget"
            config.write_text(
                'const OTHER_KEY = "other";\nthrow Error("no execution");\nconst KMA_API_KEY = "test+value"; // widget\n',
                encoding="utf-8-sig",
            )
            self.assertEqual(relay.widget_key(config), "test+value")
            config.write_text(
                'const KMA_API_KEY = getKey("other");\n', encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                relay.widget_key(config)


class LocalRelayTests(unittest.TestCase):
    endpoint = "/api/ornis/kma?nx=60&ny=127&base_date=20261210&base_time=0000"

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), relay.AtlasHandler)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def get(self, headers=None, path=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        try:
            conn.request("GET", path or self.endpoint, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.read().decode()
        finally:
            conn.close()

    def test_origin_and_no_key_leak(self):
        self.server.hub_key = "mock-hub-only"
        with (
            patch.object(relay, "hub_observation") as call,
            redirect_stderr(io.StringIO()) as log,
        ):
            for headers in (
                {"Origin": "null"},
                {"Origin": "http://outsider.test"},
                {"Sec-Fetch-Site": "same-site"},
                {"Sec-Fetch-Site": "cross-site"},
                {"Host": "outsider.test"},
            ):
                self.assertEqual(self.get(headers)[0], 403)
            self.assertEqual(
                self.get(path=self.endpoint + "&authKey=mock-incoming")[0], 400
            )
            call.assert_not_called()
            obs = {
                "kind": "dry",
                "tempC": 1.2,
                "windMps": 0,
                "nx": 60,
                "ny": 127,
                "observedAt": 0,
            }
            call.return_value = obs
            code, body = self.get(
                {
                    "Origin": f"http://127.0.0.1:{self.server.server_port}",
                    "Sec-Fetch-Site": "same-origin",
                }
            )
            self.assertEqual((code, json.loads(body)), (200, {"observation": obs}))
            self.assertNotIn("mock-hub-only", body + log.getvalue())
            self.assertNotIn("mock-incoming", log.getvalue())

    def test_errors_and_portal_fallback(self):
        self.server.hub_key = "fake-hub"
        with redirect_stderr(io.StringIO()) as log:
            for error, expected in (
                (URLError(TimeoutError()), 504),
                (TimeoutError(), 504),
                (HTTPError("fake-hub", 403, "denied", None, None), 502),
                (ValueError("fake-hub"), 502),
            ):
                with patch.object(relay, "hub_observation", side_effect=error):
                    status, body = self.get()
                    self.assertEqual(status, expected)
                    self.assertNotIn("fake-hub", body + log.getvalue())
            self.server.hub_key = ""
            with patch.dict(os.environ, {"KMA_SERVICE_KEY": ""}):
                self.assertEqual(self.get()[0], 503)
            with (
                patch.dict(os.environ, {"KMA_SERVICE_KEY": "fake%2Bportal"}),
                patch.object(
                    relay,
                    "urlopen",
                    return_value=io.BytesIO(
                        b'{"response":{"header":{"resultCode":"03"}}}'
                    ),
                ) as fopen,
            ):
                status, body = self.get()
                self.assertEqual(status, 200)
                self.assertEqual(
                    json.loads(body)["response"]["header"]["resultCode"], "03"
                )
                (url,) = fopen.call_args.args
                self.assertTrue(url.startswith(relay.KMA + "?"))
                self.assertEqual(
                    parse_qs(urlsplit(url).query)["serviceKey"], ["fake+portal"]
                )


if __name__ == "__main__":
    unittest.main()
