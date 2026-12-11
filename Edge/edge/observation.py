import math
from dataclasses import dataclass
from uuid import uuid4

from birdcam.common.geometry import overlap
from .storage import utc


@dataclass
class Track:
    started: float
    last: float
    box: tuple
    predictions: list
    image: object
    models: dict
    threshold: float
    count: int = 1


class Observations:
    def __init__(self, cfg, store):
        self.cfg = cfg
        self.store = store
        self.tracks = {}

    def finish(self, event_id, *, preserve=False):
        track = self.tracks[event_id]
        if preserve or track.last - track.started >= self.cfg["observation"]["min_duration_sec"]:
            first = track.predictions[0]
            self.store.save(
                {
                    "observation_id": event_id,
                    "device_id": self.cfg["device"]["id"],
                    "started_at": utc(track.started),
                    "ended_at": utc(track.last),
                    "predicted_species_id": first["species_id"]
                    if first["confidence"] >= track.threshold
                    else None,
                    "confidence": first["confidence"],
                    "top_k_predictions": track.predictions,
                    "frame_count": track.count,
                    "created_at": utc(),
                    **track.models,
                },
                track.image,
            )
        del self.tracks[event_id]

    def flush(self, *, preserve=False):
        for key in list(self.tracks):
            self.finish(key, preserve=preserve)

    def process(self, timestamp, rgb, models):
        params = self.cfg["observation"]
        for key, track in list(self.tracks.items()):
            if timestamp - track.last > params["lost_timeout_sec"]:
                self.finish(key)
        if rgb is None:
            return

        detector, classifier = models["detector"], models["classifier"]
        det_threshold = self.cfg["detector"].get(
            "confidence_threshold", detector.manifest["confidence_threshold"]
        )
        cls_threshold = self.cfg["classifier"].get(
            "confidence_threshold", classifier.manifest.get("confidence_threshold")
        )
        if cls_threshold is None:
            raise ValueError("Set classifier.confidence_threshold for a package with no calibrated threshold")
        identities = {
            role + "_" + key: backend.manifest[field]
            for role, backend in models.items()
            for key, field in (("id", "model_id"), ("version", "version"))
        }
        runtime = {role: backend.runtime_provenance for role, backend in models.items()
                   if getattr(backend, "runtime_provenance", None)}
        if runtime:
            identities["inference_runtime"] = runtime
        height, width = rgb.shape[:2]
        candidates = []
        for box, score in detector.detect(rgb, det_threshold):
            if score < det_threshold or not all(math.isfinite(x) for x in box):
                continue
            x0, y0, x1, y1 = box
            x0, x1 = max(0, x0), min(width, x1)
            y0, y1 = max(0, y0), min(height, y1)
            if x0 >= x1 or y0 >= y1:
                continue
            margin = detector.manifest.get("crop_margin", 0)
            dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
            crop = rgb[
                max(0, math.floor(y0 - dy)) : min(height, math.ceil(y1 + dy)),
                max(0, math.floor(x0 - dx)) : min(width, math.ceil(x1 + dx)),
            ]
            predictions = classifier.classify(crop, self.cfg["classifier"]["top_k"])
            candidates.append(((x0, y0, x1, y1), predictions, crop))

        # Assign each box and track at most once in a sampled frame.
        pairs = sorted(
            (
                (overlap(track.box, candidate[0]), key, idx)
                for key, track in self.tracks.items()
                for idx, candidate in enumerate(candidates)
            ),
            reverse=True,
        )
        assigned = {}
        used = set()
        for iou, key, idx in pairs:
            if iou > 0 and iou >= params["iou_threshold"] and key not in used and idx not in assigned:
                assigned[idx] = key
                used.add(key)
        for idx, (box, predictions, crop) in enumerate(candidates):
            if idx in assigned:
                track = self.tracks[assigned[idx]]
                track.box, track.last, track.count = box, timestamp, track.count + 1
                if predictions[0]["confidence"] > track.predictions[0]["confidence"]:
                    track.predictions, track.image = predictions, crop.copy()
            else:
                self.tracks[str(uuid4())] = Track(
                    timestamp, timestamp, box, predictions, crop.copy(), identities, cls_threshold
                )
