"""BirdCam management server. Run with uvicorn birdcam.server:create_app --factory."""

import hmac
import io
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import UUID

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from birdcam.packages import check_name, read_labels, resolve_artifact, unpack_package

from .schemas import Actual, Desired, Heartbeat, Observation, Review, device_name, utc_now, utc_text
from .store import DETAIL_QUERY, Store, describe, desired_state, device_info, encode, ensure_device, register_species


def model_key(manifest):
    return f'{manifest["model_id"]}@{manifest["version"]}'


def read_model(folder):
    manifest = json.loads((folder / "files" / "manifest.json").read_text(encoding="utf-8"))
    return {**resolve_artifact(manifest), "key": model_key(manifest), "labels": read_labels(folder / "files")}


def checked_key(key):
    try:
        model_id, version = key.split("@")
        check_name(model_id)
        check_name(version)
    except ValueError as exc:
        raise HTTPException(422, "invalid package key") from exc
    return key


def time_filter(started_from, started_to):
    clauses, args = [], []
    for operator, value in ((">=", started_from), ("<", started_to)):
        if value is not None:
            try:
                args.append(utc_text(value))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            clauses.append(f"o.started_at {operator} ?")
    if len(args) == 2 and args[0] >= args[1]:
        raise HTTPException(422, "started_from must precede started_to")
    return clauses, args


def where(clauses):
    return " WHERE " + " AND ".join(clauses) if clauses else ""


def create_app(data_dir=None, token=None, *, offline_after_sec=None):
    from .atlas import atlas_lifespan, atlas_routes

    token = token if token is not None else os.getenv("BIRDCAM_API_TOKEN")
    if not token:
        raise ValueError("set BIRDCAM_API_TOKEN to the management API token")
    if offline_after_sec is None:
        offline_after_sec = float(os.getenv("BIRDCAM_OFFLINE_AFTER_SEC", "90"))
    if not offline_after_sec > 0:
        raise ValueError("offline_after_sec must be positive")
    store = Store(Path(data_dir or os.getenv("BIRDCAM_SERVER_DATA", "server_data")))
    app = FastAPI(title="BirdCam Management API", version="0.1.0", lifespan=atlas_lifespan(store.root))
    api = "/api/v1"

    def authenticate(authorization: str | None = Header(default=None)):
        expected = f"Bearer {token}".encode()
        if not hmac.compare_digest((authorization or "").encode(), expected):
            raise HTTPException(401, "valid bearer token required", headers={"WWW-Authenticate": "Bearer"})

    protected = [Depends(authenticate)]
    app.include_router(atlas_routes(protected))
    from .device_settings import install
    install(app, api, store, protected)

    def package_path(key):
        folder = store.registry / ("pkg-" + checked_key(key))
        if not folder.is_dir():
            raise HTTPException(404, "model package not found")
        # NTFS also resolves other spellings of the same pathname.
        manifest = json.loads((folder / "files" / "manifest.json").read_text(encoding="utf-8"))
        if model_key(manifest) != key:
            raise HTTPException(404, "model package not found")
        return folder

    def checked_device(device_id):
        try:
            return device_name(device_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/health")
    def health():
        with store.connect() as con:
            con.execute("SELECT count(*) FROM devices").fetchone()
        return {"status": "ok"}

    @app.post(api + "/observations", dependencies=protected)
    def upload_observation(metadata: str = Form(...), image: UploadFile = File(...)):
        try:
            item = Observation.model_validate_json(metadata).metadata()
        except ValidationError as exc:
            raise HTTPException(422, str(exc)) from exc
        jpeg = image.file.read(16 * 1024 * 1024 + 1)
        if len(jpeg) > 16 * 1024 * 1024:
            raise HTTPException(413, "representative JPEG exceeds 16 MiB")
        try:
            with Image.open(io.BytesIO(jpeg)) as candidate:
                if candidate.format != "JPEG":
                    raise HTTPException(422, "image must be JPEG")
                candidate.load()
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
            raise HTTPException(422, "invalid representative JPEG") from exc
        return store.persist(item, jpeg)

    @app.get(api + "/observations")
    def observations(started_from: datetime | None = None, started_to: datetime | None = None,
                     species_id: str | None = None, device_id: str | None = None,
                     min_confidence: float | None = Query(None, ge=0, le=1),
                     max_confidence: float | None = Query(None, ge=0, le=1),
                     review_status: str | None = None, limit: int = Query(25, ge=1, le=200),
                     offset: int = Query(0, ge=0)):
        clauses, args = time_filter(started_from, started_to)
        if min_confidence is not None and max_confidence is not None and min_confidence > max_confidence:
            raise HTTPException(422, "min_confidence exceeds max_confidence")
        for expression, value in (("o.predicted_species_id=?", species_id), ("o.device_id=?", device_id),
                                  ("o.confidence>=?", min_confidence), ("o.confidence<=?", max_confidence),
                                  ("o.review_status=?", review_status)):
            if value is not None:
                clauses.append(expression)
                args.append(value)
        conditions = where(clauses)
        with store.connect() as con:
            con.execute("BEGIN")
            total = con.execute("SELECT COUNT(*) FROM observations o" + conditions, args).fetchone()[0]
            rows = con.execute(DETAIL_QUERY + conditions +
                               " ORDER BY o.started_at DESC, o.observation_id LIMIT ? OFFSET ?", [*args, limit, offset])
            return {"items": [describe(row) for row in rows], "total": total, "limit": limit, "offset": offset}

    @app.get(api + "/observations/{uid}")
    def detail(uid: UUID):
        with store.connect() as con:
            return store.detail(con, uid)

    @app.get(api + "/observations/{uid}/image")
    def image_file(uid: UUID):
        with store.connect() as con:
            row = con.execute("SELECT image_path FROM observations WHERE observation_id=?", (str(uid),)).fetchone()
        if row is None:
            raise HTTPException(404, "observation not found")
        path = store.root / row["image_path"]
        if not path.is_file():
            raise HTTPException(503, "image missing; replay original observation to repair")
        return FileResponse(path, media_type="image/jpeg")

    @app.patch(api + "/observations/{uid}/review", dependencies=protected)
    def review(uid: UUID, update: Review):
        return store.review(uid, update)

    @app.get(api + "/species")
    def species():
        with store.connect() as con:
            return {"items": [dict(row) for row in con.execute("SELECT * FROM species ORDER BY name,species_id")]}

    @app.get(api + "/statistics")
    def statistics(started_from: datetime | None = None, started_to: datetime | None = None):
        clauses, args = time_filter(started_from, started_to)
        conditions = where(clauses)
        with store.connect() as con:
            con.execute("BEGIN")
            count, taxa = con.execute("SELECT count(*), count(DISTINCT predicted_species_id) FROM observations o"
                                      + conditions, args).fetchone()
            pending = con.execute("SELECT count(*) FROM observations WHERE review_status='pending'").fetchone()[0]
            hours = con.execute("SELECT substr(started_at,1,13)||':00:00Z' AS hour,count(*) AS count "
                                "FROM observations o" + conditions + " GROUP BY hour ORDER BY hour", args)
            groups = con.execute("""SELECT predicted_species_id AS species_id,s.name,count(*) AS count
                                    FROM observations o LEFT JOIN species s ON s.species_id=o.predicted_species_id"""
                                 + conditions + " GROUP BY predicted_species_id ORDER BY count DESC,species_id", args)
            return {"observations": count, "species": taxa, "pending": pending,
                    "by_hour": [dict(r) for r in hours], "by_species": [dict(r) for r in groups]}

    @app.post(api + "/devices/heartbeat", dependencies=protected)
    def heartbeat(body: Heartbeat):
        timestamp = utc_now()
        with store.connect(write=True) as con:
            ensure_device(con, body.device_id)
            con.execute("UPDATE devices SET heartbeat=?,last_heartbeat=? WHERE device_id=?",
                        (encode(body.model_dump()), timestamp, body.device_id))
        return {"device_id": body.device_id, "last_heartbeat": timestamp}

    @app.get(api + "/devices")
    def devices():
        with store.connect() as con:
            return {"items": [device_info(row, offline_after_sec) for row in
                              con.execute("SELECT * FROM devices ORDER BY device_id")]}

    @app.get(api + "/models")
    def models():
        return {"items": [read_model(path) for path in sorted(store.registry.glob("pkg-*")) if path.is_dir()]}

    @app.post(api + "/models", dependencies=protected)
    def upload_model(package: UploadFile = File(...)):
        with tempfile.TemporaryDirectory(dir=store.registry, prefix=".upload-") as staging:
            entry = Path(staging) / "entry"
            entry.mkdir()
            archive = entry / "package.zip"
            with archive.open("wb") as output:
                shutil.copyfileobj(package.file, output)
            try:
                manifest = unpack_package(archive, entry / "files")
                key = model_key(manifest)
                record = read_model(entry)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            destination = store.registry / ("pkg-" + checked_key(key))
            # Same-filesystem rename exposes a fully verified package and download together.
            with store.connect(write=True) as con:
                for path in store.registry.glob("pkg-*"):
                    registered_key = path.name.removeprefix("pkg-")
                    registered_id, registered_version = registered_key.split("@")
                    if registered_id.casefold() != manifest["model_id"].casefold():
                        continue
                    if (registered_id != manifest["model_id"] or
                            (registered_version.casefold() == manifest["version"].casefold() and registered_key != key)):
                        raise HTTPException(409, "model ID/version conflicts with an existing spelling")
                    if read_model(path)["role"] != manifest["role"]:
                        raise HTTPException(409, "model ID already belongs to a different role")
                if destination.exists():
                    if read_model(destination) != record:
                        raise HTTPException(409, "model ID and version already have different content")
                else:
                    entry.rename(destination)
                if manifest["role"] == "classifier":
                    register_species(con, record["labels"])
            return record

    @app.get(api + "/models/{key}")
    def model(key: str):
        return read_model(package_path(key))

    @app.get(api + "/models/{key}/manifest")
    def manifest(key: str):
        return json.loads((package_path(key) / "files" / "manifest.json").read_text(encoding="utf-8"))

    @app.get(api + "/models/{key}/download", dependencies=protected)
    def download(key: str):
        return FileResponse(package_path(key) / "package.zip", media_type="application/zip", filename=f"{key}.zip")

    @app.get(api + "/devices/{device_id}/desired-state", dependencies=protected)
    def get_desired(device_id: str):
        with store.connect() as con:
            return desired_state(con.execute("SELECT * FROM devices WHERE device_id=?",
                                             (checked_device(device_id),)).fetchone())

    @app.put(api + "/devices/{device_id}/desired-state", dependencies=protected)
    def set_desired(device_id: str, body: Desired):
        checked_device(device_id)
        for role, key in body.model_dump().items():
            if key is not None and read_model(package_path(key))["role"] != role:
                raise HTTPException(422, f"{key} does not have role {role}")
        with store.connect(write=True) as con:
            ensure_device(con, device_id)
            con.execute("UPDATE devices SET desired=?, revision=revision+1 WHERE device_id=?",
                        (encode(body.model_dump()), device_id))
            return desired_state(con.execute("SELECT * FROM devices WHERE device_id=?", (device_id,)).fetchone())

    @app.put(api + "/devices/{device_id}/actual-state", dependencies=protected)
    def set_actual(device_id: str, body: Actual):
        checked_device(device_id)
        for key in (body.detector, body.classifier):
            if key is not None:
                checked_key(key)
        with store.connect(write=True) as con:
            ensure_device(con, device_id)
            target = desired_state(con.execute("SELECT * FROM devices WHERE device_id=?", (device_id,)).fetchone())
            if body.revision != target["revision"]:
                raise HTTPException(409, "superseded or unknown desired revision")
            if body.status == "active":
                for role in ("detector", "classifier"):
                    if target[role] is not None and target[role] != getattr(body, role):
                        raise HTTPException(409, "active models differ from desired revision")
            record = {**body.model_dump(), "reported_at": utc_now()}
            con.execute("UPDATE devices SET actual=? WHERE device_id=?", (encode(record), device_id))
            return record

    dashboard = Path(__file__).resolve().parent / "dashboard"
    if dashboard.is_dir():
        app.mount("/static", StaticFiles(directory=str(dashboard)), name="static")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(dashboard / "index.html")

    return app
