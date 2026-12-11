"""Set BIRDCAM_BROWSER=msedge, chrome, or chromium for the live browser acceptance test."""

import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


@pytest.mark.skipif(not os.getenv("BIRDCAM_BROWSER"), reason="opt-in browser and Playwright required")
def test_live_dashboard_review_and_deployment(tmp_path, monkeypatch):
    import uvicorn
    from playwright.sync_api import expect, sync_playwright

    from birdcam.edge.__main__ import run
    from birdcam.edge.config import prepare_config
    from birdcam.export import export_mock
    from birdcam.packages import pack_package
    from birdcam.server import create_app

    token = "temporary-browser-test"
    monkeypatch.setenv("BIRDCAM_API_TOKEN", token)
    # A heartbeat fixture verifies units in the device view on hosts without Tegra sensors.
    monkeypatch.setattr("birdcam.edge.remote.metrics", lambda device: {
        "gpu_percent": 36.0, "gpu_thermal_zone_celsius": 37.875,
    })
    initial_detector, initial_classifier = export_mock(tmp_path / "models")
    _, next_classifier = export_mock(tmp_path / "models", "1.1.0")
    _, unsupported = export_mock(tmp_path / "models", "2.0.0")
    manifest_file = unsupported / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["backend"] = "onnx"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    registry_archives = []
    for package in (initial_detector, initial_classifier, next_classifier, unsupported):
        archive = tmp_path / f"{package.parent.name}-{package.name}.zip"
        pack_package(package, archive)
        registry_archives.append(archive)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        app = create_app(tmp_path / "management", token)
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        stop = threading.Event()
        try:
            expires = time.monotonic() + 10
            while not server.started:
                assert thread.is_alive() and time.monotonic() < expires
                time.sleep(.05)
            cfg = prepare_config({
                "device": {"id": "browser-edge"},
                "capture": {"source": "synthetic", "frame_count": 18, "sample_fps": 2},
                "observation": {"lost_timeout_sec": 2},
                "detector": {"model_package": initial_detector},
                "classifier": {"model_package": initial_classifier},
                "sync": {"server_url": url, "retry_interval_sec": .15, "heartbeat_interval_sec": .2},
                "deployment": {"poll_interval_sec": .15},
            }, tmp_path)
            with ThreadPoolExecutor(max_workers=1) as executor:
                edge = executor.submit(run, cfg, watch=True, stop=stop)
                try:
                    with sync_playwright() as api:
                        name = os.environ["BIRDCAM_BROWSER"]
                        browser = api.chromium.launch(channel=None if name == "chromium" else name)
                        page = browser.new_page(locale="ko-KR", timezone_id="Asia/Seoul",
                                                viewport={"width": 1260, "height": 960})
                        errors = []
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        page.goto(url)
                        page.get_by_role("button", name="현재 화면 새로고침").click()
                        expect(page.locator("#today-count")).to_have_text("2")
                        expect(page.locator("#species-count")).to_have_text("2")
                        page.wait_for_function("""() => {
                            const imgs = [...document.querySelectorAll('#recent img')];
                            return imgs.length === 2 && imgs.every(i => i.complete && i.naturalWidth > 0)
                        }""")
                        evidence = os.getenv("BIRDCAM_BROWSER_EVIDENCE")
                        if evidence:
                            path = Path(evidence)
                            path.mkdir(exist_ok=True, parents=True)
                            page.screenshot(path=str(path / "overview.png"), full_page=True)
                        page.get_by_role("link", name="관측", exact=True).click()
                        page.locator("#results .card").first.click()
                        predicted = page.locator("#detail .state dd").first.inner_text()
                        page.get_by_label("검수 결과").select_option("corrected")
                        page.get_by_label("수정한 종 ID").fill("birdcam:japanese_tit")
                        page.get_by_role("button", name="검수 저장").click()
                        page.get_by_label("서버에 설정한 토큰").fill(token)
                        page.get_by_role("button", name="적용", exact=True).click()
                        expect(page.locator("#detail-notice")).to_have_text("검수를 저장했습니다.")
                        assert page.locator("#detail .state dd").first.inner_text() == predicted
                        expect(page.locator("#detail .state")).to_contain_text("종 수정")
                        page.get_by_role("button", name="상세 닫기").click()
                        page.get_by_label("검수 상태", exact=True).select_option("corrected")
                        page.get_by_role("button", name="조회", exact=True).click()
                        expect(page.locator("#result-count")).to_have_text("관측 1건")

                        page.get_by_role("link", name="모델", exact=True).click()
                        for index, archive in enumerate(registry_archives, 1):
                            page.locator('#upload input[type="file"]').set_input_files(str(archive))
                            page.get_by_role("button", name="패키지 등록").click()
                            expect(page.locator("#model-list button")).to_have_count(index)
                        page.locator("#model-list .list-row").filter(has_text="mock-classifier@1.1.0").get_by_role("button").click()
                        expect(page.locator("#detail")).to_contain_text("birdcam:tree_sparrow")
                        page.get_by_role("button", name="상세 닫기").click()

                        page.get_by_role("link", name="배포", exact=True).click()
                        page.get_by_label("Classifier", exact=True).select_option("mock-classifier@1.1.0")
                        page.get_by_role("button", name="배포 요청").click()
                        expect(page.get_by_text("활성 Classifier", exact=True).locator("xpath=following-sibling::dd[1]")).to_have_text(
                            "mock-classifier@1.1.0", timeout=15000)
                        expect(page.locator("#deploy-state")).to_contain_text("mock-detector@1.0.0")
                        page.get_by_label("Classifier", exact=True).select_option("mock-classifier@2.0.0")
                        page.get_by_role("button", name="배포 요청").click()
                        expect(page.locator("#deploy-state")).to_contain_text("이전 모델 복구", timeout=15000)
                        expect(page.locator("#deploy-state")).to_contain_text("Unsupported inference")
                        expect(page.get_by_text("활성 Classifier", exact=True).locator("xpath=following-sibling::dd[1]")).to_have_text(
                            "mock-classifier@1.1.0")
                        page.get_by_label("Classifier", exact=True).select_option("mock-classifier@1.0.0")
                        page.get_by_role("button", name="배포 요청").click()
                        expect(page.get_by_text("활성 Classifier", exact=True).locator("xpath=following-sibling::dd[1]")).to_have_text(
                            "mock-classifier@1.0.0", timeout=15000)
                        page.get_by_role("link", name="장비", exact=True).click()
                        expect(page.locator("#device-list")).to_contain_text("Online")
                        expect(page.locator("#device-list")).to_contain_text("GPU 사용률 · 36%")
                        expect(page.locator("#device-list")).to_contain_text("GPU 열 구역 온도 · 37.875 °C")
                        page.set_viewport_size({"width": 390, "height": 844})
                        page.get_by_role("link", name="개요", exact=True).click()
                        expect(page.locator("#pending-count")).to_have_text("1")
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                        # Render the optional execution metadata on a narrow screen with a UI fixture.
                        def runtime_detail(route):
                            response = route.fetch()
                            detail = response.json()
                            detail["inference_runtime"] = {
                                "classifier": {"executor": "onnxruntime", "provider": "CPUExecutionProvider"},
                                "detector": {"executor": "tensorrt", "requested_precision": "fp16",
                                             "engine_sha256": "a" * 64},
                            }
                            route.fulfill(response=response, json=detail)

                        page.route("**/api/v1/observations/*", runtime_detail)
                        page.locator("#recent .card").first.click()
                        expect(page.locator("#detail")).to_contain_text("ONNX Runtime · CPUExecutionProvider")
                        expect(page.locator("#detail")).to_contain_text("TensorRT · FP16 요청")
                        expect(page.locator("#detail")).to_contain_text("a" * 64)
                        assert page.locator("#detail").evaluate("modal => modal.scrollWidth <= modal.clientWidth")
                        assert not errors
                        browser.close()
                finally:
                    stop.set()
                    edge.result(timeout=12)
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()
