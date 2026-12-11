import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from birdcam.edge.capture import frames
from birdcam.edge.config import prepare_config


def capture(tmp_path, source):
    return prepare_config({"device": {"id": "test"}, "capture": {"source": source, "width": 1280, "height": 720},
                           "detector": {"model_package": "."}, "classifier": {"model_package": "."}}, tmp_path)["capture"]


@pytest.mark.parametrize("source", ["csi:1", "v4l2:0"])
def test_camera_backend_arguments_and_release(source, tmp_path, monkeypatch):
    calls = []
    stream = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, np.zeros((3,4,3), dtype=np.uint8)),
                             set=lambda *args: calls.append(args), release=lambda: calls.append("released"))
    def open_stream(*args):
        calls.append(args)
        return stream
    cv = SimpleNamespace(VideoCapture=open_stream, CAP_GSTREAMER=1, CAP_V4L2=2, CAP_PROP_FRAME_WIDTH=3,
                         CAP_PROP_FRAME_HEIGHT=4, CAP_PROP_BUFFERSIZE=5, COLOR_BGR2RGB=6,
                         videoio_registry=SimpleNamespace(hasBackend=lambda _: True), cvtColor=lambda rgb, code: rgb)
    monkeypatch.setitem(sys.modules, "cv2", cv)
    iterator = frames(capture(tmp_path, source), threading.Event())
    _, rgb = next(iterator)
    iterator.close()
    assert rgb.shape == (3,4,3) and calls[-1] == "released"
    if source.startswith("csi"):
        pipeline, backend = calls[0]
        assert backend == cv.CAP_GSTREAMER and "nvarguscamerasrc sensor-id=1" in pipeline
        assert "width=(int)1280,height=(int)720" in pipeline and "appsink max-buffers=1 drop=true" in pipeline
        cv.videoio_registry.hasBackend = lambda _: False
        with pytest.raises(RuntimeError, match="GStreamer"):
            next(frames(capture(tmp_path, source), threading.Event()))
    else:
        assert calls[0] == (0, cv.CAP_V4L2) and (cv.CAP_PROP_BUFFERSIZE, 1) in calls


def test_invalid_camera_selector(tmp_path):
    with pytest.raises(ValueError, match="camera index"):
        capture(tmp_path, "csi:invalid")
