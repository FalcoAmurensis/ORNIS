"""Read-only iNaturalist API v1 adapter."""

from __future__ import annotations

import http.client
import json
import re
import socket
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from ipaddress import ip_address
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .core import Invalid, now
from .pool import Candidate, allowed

API = "https://api.inaturalist.org/v1"
MEDIA = {"inaturalist-open-data.s3.amazonaws.com", "static.inaturalist.org"}
REGIONS = ("kr", "east-asia", "world")
TRANSIENT = (TimeoutError, ConnectionError, URLError, http.client.IncompleteRead)


class Network(Exception):
    def __init__(self, message, retryable=False, retry_at=0):
        super().__init__(message)
        self.retryable = retryable
        self.retry_at = retry_at


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def validated_url(url, hosts):
    u = urlsplit(url)
    if u.scheme != "https" or u.hostname not in hosts or u.netloc != u.hostname or u.fragment:
        raise Invalid("untrusted provider URL")
    return u


def media_url(url, size):
    u = validated_url(url, MEDIA)
    match = re.fullmatch(
        r"(/photos/\d+/)(?:square|thumb|small|medium|large|original)(\.[A-Za-z0-9]+)", u.path
    )
    if not match or size not in ("large", "medium"):
        raise Invalid("unsupported iNaturalist photo URL")
    return urlunsplit((u.scheme, u.netloc, match[1] + size + match[2], u.query, ""))


def retry_seconds(value):
    if value:
        try:
            return max(0, float(value))
        except ValueError:
            try:
                return max(0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return 0


class HTTP:
    def __init__(self, options):
        self.options = options
        self.next_request = 0
        self.cooldown_until = 0
        self.opener = build_opener(NoRedirect())

    @contextmanager
    def open(self, url, hosts):
        host = validated_url(url, hosts).hostname
        if self.cooldown_until - time.time() > 60:
            raise Network("provider Retry-After is still active", True, self.cooldown_until)
        if self.cooldown_until > time.time():
            time.sleep(self.cooldown_until - time.time())
        time.sleep(max(0, self.next_request - time.monotonic()))
        self.next_request = time.monotonic() + self.options["interval"]
        try:
            addrs = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            if not addrs or any(not ip_address(x[4][0]).is_global for x in addrs):
                raise Invalid("private or unresolved provider address")
            req = Request(url, headers={"User-Agent": "bird-data-engine/0.1 (bird dataset metadata)"})
            with self.opener.open(req, timeout=self.options["timeout"]) as response:
                yield response
        except HTTPError as exc:
            wait = retry_seconds(exc.headers.get("Retry-After"))
            exc.close()
            if wait:
                self.cooldown_until = time.time() + wait
            raise Network(
                f"HTTP {exc.code} from {host}",
                exc.code == 429 or 500 <= exc.code < 600,
                time.time() + wait if wait else 0,
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            # File-system failures raised by a streaming consumer must not be classified as HTTP errors.
            if not isinstance(exc, (*TRANSIENT, socket.gaierror, http.client.HTTPException)):
                raise
            raise Network(f"{host}: {exc}", True) from exc

    def retry(self, fn):
        for attempt in range(self.options["attempts"]):
            try:
                return fn()
            except Network as exc:
                delay = max(2**attempt, exc.retry_at - time.time())
                if not exc.retryable or attempt + 1 == self.options["attempts"] or delay > 60:
                    raise
                time.sleep(delay)

    def json(self, endpoint, params):
        url = API + endpoint + "?" + urlencode(params)

        def fetch():
            with self.open(url, {"api.inaturalist.org"}) as response:
                body = response.read(8 * 1024 * 1024 + 1)
                if len(body) > 8 * 1024 * 1024:
                    raise Network("metadata page too large")
                try:
                    data = json.loads(body)
                    if not isinstance(data["results"], list) or type(data["total_results"]) is not int:
                        raise ValueError("unexpected results shape")
                except (KeyError, TypeError, ValueError) as exc:
                    raise Network("invalid iNaturalist response schema") from exc
                return data

        return self.retry(fetch)


class INaturalist:
    def __init__(self, cfg, client=None):
        self.cfg = cfg
        self.http = client or HTTP(cfg["http"])
        self.kr_id = None

    def resolve_taxon(self, query):
        page = self.http.json("/taxa", {"q": query, "is_active": "true", "per_page": 100})
        fields = ("id", "name", "rank", "is_active", "iconic_taxon_name", "preferred_common_name")
        results = [{k: t.get(k) for k in fields} for t in page["results"]]
        if page["total_results"] > len(results):
            raise Invalid("ambiguous taxon search exceeds one page; narrow the query")
        return results

    def region(self, region):
        if region == "world":
            return {}
        if region == "east-asia":
            return {"swlat": 18, "swlng": 73, "nelat": 54, "nelng": 146}
        if region != "kr":
            raise Invalid("invalid region")
        if self.kr_id is None:
            data = self.http.json("/places/autocomplete", {"q": "South Korea", "per_page": 20})
            places = [
                p
                for p in data["results"]
                if p.get("admin_level") == 0 and p.get("name") == "South Korea"
            ]
            if len(places) != 1:
                raise Network("South Korea country place is unresolved")
            self.kr_id = places[0]["id"]
        return {"place_id": self.kr_id}

    def params(self, q, region):
        p = dict(taxon_id=q["taxon_id"], photos="true", quality_grade="research", **self.region(region))
        for name in ("d1", "d2"):
            if q.get(name):
                p[name] = q[name]
        return p

    def scan(self, q, region, license, count_photos=False):
        row = {
            "species": q["species"],
            "source": "inaturalist",
            "taxon_id": q["taxon_id"],
            "region": region,
            "photo_license": license,
            "quality_grade": "research",
            "queried_at": now(),
            "target": q["target"],
            "observation_count": None,
            "photo_count": None,
            "shortage": None,
            "count_unit": "observations",
            "status": "ok",
            "error": None,
        }
        try:
            params = self.params(q, region)
            row["filter"] = params
            page = self.http.json("/observations", {**params, "photo_license": license, "per_page": 1})
            row["observation_count"] = page["total_results"]
            if count_photos:
                ids = set()
                for candidates, _ in self.iter_candidates({**q, "licenses": [license]}, region, 0):
                    ids.update(
                        c.external_id
                        for c in candidates
                        if c.license == license and allowed(self.cfg, c.source, c.license, c.author)
                    )
                row.update(
                    photo_count=len(ids),
                    shortage=max(0, q["target"] - len(ids)),
                    count_unit="unique_eligible_photos",
                )
        except (Invalid, Network, KeyError, TypeError, ValueError) as exc:
            row.update(
                status="unavailable" if row["observation_count"] is None else "partial", error=str(exc)
            )
        return row

    def iter_candidates(self, q, region, after):
        params = {
            **self.params(q, region),
            "per_page": 50,
            "order_by": "id",
            "order": "asc",
            "photo_license": ",".join(q["licenses"]),
        }
        while True:
            page = self.http.json("/observations", {**params, "id_above": after})["results"]
            if not page:
                return
            candidates = []
            for obs in page:
                if not isinstance(obs, dict) or not isinstance(obs.get("photos"), list):
                    raise Network("invalid observation/photos schema")
                oid = obs.get("id")
                if type(oid) is not int or oid <= after:
                    raise Network("invalid observation cursor")
                after = oid
                taxon = obs.get("taxon") or {}
                if not isinstance(taxon, dict):
                    raise Network("invalid observation taxon")
                for photo in obs["photos"]:
                    if not isinstance(photo, dict) or type(photo.get("id")) is not int:
                        raise Network("invalid photo ID")
                    raw_license = photo.get("license_code")
                    if any(
                        v is not None and not isinstance(v, str)
                        for v in (
                            raw_license,
                            photo.get("attribution"),
                            photo.get("url"),
                            taxon.get("name"),
                        )
                    ):
                        raise Network("invalid photo metadata schema")
                    candidates.append(
                        Candidate(
                            "inaturalist",
                            str(photo["id"]),
                            str(oid),
                            taxon.get("name", ""),
                            q["species_id"] if taxon.get("id") == q["taxon_id"] else None,
                            "bird",
                            (raw_license or "").lower(),
                            photo.get("attribution") or "",
                            f"https://www.inaturalist.org/observations/{oid}",
                            "public",
                            region,
                            obs.get("observed_on"),
                            photo.get("url") or "",
                            {
                                "taxon_id": taxon.get("id"),
                                "observation_license": obs.get("license_code"),
                                "photo_license": raw_license,
                                "photo_id": photo["id"],
                                "size": q["size"],
                                "original_url": photo.get("url"),
                                "original_dimensions": photo.get("original_dimensions"),
                            },
                        )
                    )
            yield candidates, after
            if len(page) < params["per_page"]:
                return

    def open_asset(self, c):
        return self.http.open(media_url(c.media, c.metadata["size"]), MEDIA)
