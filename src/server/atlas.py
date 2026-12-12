"""Serve ORNIS Atlas alongside the BirdCam dashboard."""

import asyncio
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Event, Thread

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from Atlas.tools.ornis.art_v25.build import render_page
from Atlas.tools.ornis.world_service import MAX_WORLD_BODY, worker, world_action
from Atlas.tools.ornis.world_store import WorldStore
from Atlas.tools.serve_ornis_atlas import weather_observation


def atlas_lifespan(data_dir):
    @asynccontextmanager
    async def lifespan(app):
        world_path = Path(os.getenv("BIRDCAM_ATLAS_WORLD_DB") or data_dir / "atlas/world.sqlite")
        feed = os.getenv("BIRDCAM_ATLAS_BIRDCAM_DB")
        app.state.atlas_world = WorldStore(world_path)
        stop = Event()
        clock = Thread(
            target=worker,
            args=(app.state.atlas_world, stop, Path(feed) if feed else None),
            daemon=True,
            name="ornis-atlas-clock",
        )
        clock.start()
        try:
            yield
        finally:
            stop.set()
            await asyncio.to_thread(clock.join)

    return lifespan


@lru_cache(maxsize=3)
def atlas_html(template="atlas"):
    html = render_page(
        template,
        dashboard_link='<a class="dashboard-link" href="/">BirdCam 대시보드</a>',
    )
    if template == "viewer":
        html = html.replace('href="ornis_atlas.html"', 'href="/atlas/"')
    return html.encode("utf-8")


def require_same_origin(request):
    origin = request.headers.get("origin")
    server_origin = f"{request.url.scheme}://{request.url.netloc}"
    fetch_site = request.headers.get("sec-fetch-site", "none")
    if origin not in (None, server_origin) or fetch_site not in {"same-origin", "none"}:
        raise HTTPException(403, "same-origin request required")


def atlas_routes(protected):
    pages = APIRouter(include_in_schema=False)
    router = APIRouter(prefix="/atlas", include_in_schema=False)
    no_cache = {"Cache-Control": "no-store"}

    # Both entry points use the same cached client and one world worker.
    # The browser selects the presentation from the path on first load.
    @pages.get("/terrarium/", response_class=HTMLResponse)
    @router.get("/", response_class=HTMLResponse)
    def atlas_page():
        return HTMLResponse(atlas_html(), headers=no_cache)

    @router.get("/ornis-world-assets.html", response_class=HTMLResponse)
    def atlas_gallery():
        return HTMLResponse(atlas_html("gallery"), headers=no_cache)

    @router.get("/bird_asset_viewer.html", response_class=HTMLResponse)
    def atlas_birds():
        return HTMLResponse(atlas_html("viewer"), headers=no_cache)

    @router.get("/api/world/{action}")
    def read_world(action: str, request: Request):
        require_same_origin(request)
        code, data = world_action(request.app.state.atlas_world, action, request.url.query)
        return JSONResponse(data, status_code=code, headers=no_cache)

    @router.post("/api/world/{action}", dependencies=protected)
    async def edit_world(action: str, request: Request):
        require_same_origin(request)
        body = bytearray()
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() == "application/json":
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_WORLD_BODY:
                    break
                body.extend(chunk)
            else:
                if body:
                    code, data = await run_in_threadpool(
                        world_action, request.app.state.atlas_world, action, "", body,
                    )
                    return JSONResponse(data, status_code=code, headers=no_cache)
        return JSONResponse({"error": "JSON 요청 크기 또는 형식 오류"}, status_code=400, headers=no_cache)

    @router.get("/api/ornis/kma")
    def atlas_weather(request: Request):
        require_same_origin(request)
        code, data = weather_observation(request.url.query, os.getenv("KMA_API_KEY", "").strip())
        return JSONResponse(data, status_code=code, headers=no_cache)

    pages.include_router(router)
    return pages
