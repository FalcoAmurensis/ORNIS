import heapq
import math
from dataclasses import dataclass
from uuid import uuid4

from birdcam.common.geometry import overlap

from .nano_memory import NANO_CROP_BUDGET
from .storage import StagedImage, utc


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
        self._crop_budget = NANO_CROP_BUDGET if cfg.get("runtime", {}).get("profile") == "nano_2gb" else None
        self._crop_bytes = 0

    def set_image_budget(self, limit_bytes):
        """Resize at a frame boundary. Never read already staged JPEGs back into RAM."""
        if type(limit_bytes) is not int or limit_bytes < 0:
            raise ValueError("Image budget must be a non-negative integer byte count")
        if self._crop_budget is None:
            self._crop_bytes = sum(track.image.nbytes for track in self.tracks.values())
        self._crop_budget = limit_bytes
        if self._crop_bytes <= limit_bytes:
            return
        # Holding tracks rather than images releases each buffer as soon as the
        # durable replacement succeeds. A failed write leaves that track intact.
        for track in sorted(self.tracks.values(), key=lambda row: row.image.nbytes, reverse=True):
            size = track.image.nbytes
            track.image = self.store.stage_image(track.image)
            self._crop_bytes -= size
            if self._crop_bytes <= limit_bytes:
                break

    def _representative(self, crop, previous=None):
        if self._crop_budget is None:
            return crop.copy()
        if (previous is not None and not isinstance(previous, StagedImage)
                and previous.shape == crop.shape and self._crop_bytes <= self._crop_budget):
            previous[:] = crop
            return previous
        retained = self._crop_bytes - (previous.nbytes if previous is not None else 0)
        # Keep the old candidate intact until its replacement is ready. A spilled
        # JPEG is already encoded at the final quality and can be promoted as-is.
        image = crop.copy() if self._crop_bytes + crop.nbytes <= self._crop_budget else self.store.stage_image(crop)
        if isinstance(previous, StagedImage):
            previous.discard()
        self._crop_bytes = retained + image.nbytes
        return image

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
        if self._crop_budget is not None:
            self._crop_bytes -= track.image.nbytes
            if isinstance(track.image, StagedImage):
                track.image.discard()
        del self.tracks[event_id]

    def flush(self, *, preserve=False):
        for key in list(self.tracks):
            self.finish(key, preserve=preserve)

    def process(self, timestamp, rgb, models):
        params = self.cfg["observation"]
        expired = [key for key, track in self.tracks.items() if timestamp - track.last > params["lost_timeout_sec"]]
        for key in expired:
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

        assigned = self._assign(candidates, params["iou_threshold"])
        for idx, (box, predictions, crop) in enumerate(candidates):
            if idx in assigned:
                track = self.tracks[assigned[idx]]
                track.box, track.last, track.count = box, timestamp, track.count + 1
                if predictions[0]["confidence"] > track.predictions[0]["confidence"]:
                    track.predictions, track.image = predictions, self._representative(crop, track.image)
            else:
                self.tracks[str(uuid4())] = Track(
                    timestamp, timestamp, box, predictions, self._representative(crop), identities, cls_threshold
                )

    def _assign(self, candidates, threshold):
        """Keep one best edge per candidate, preserving descending (IoU, track ID, index)."""
        if not candidates or not self.tracks:
            return {}
        available = dict(enumerate(sorted(self.tracks, reverse=True)))
        queue = []

        def offer(idx):
            box = candidates[idx][0]
            best = 0
            for rank, key in available.items():
                score = overlap(self.tracks[key].box, box)
                if score > best and score >= threshold:
                    best, choice = score, rank
                    if score == 1:
                        break
            if best:
                heapq.heappush(queue, (-best, choice, -idx))

        for idx in range(len(candidates)):
            offer(idx)
        assigned = {}
        while queue and available:
            _, choice, negative_idx = heapq.heappop(queue)
            idx = -negative_idx
            if choice in available:
                assigned[idx] = available.pop(choice)
            else:
                # A higher-ranked match took this track. Re-evaluate only this
                # candidate against remaining tracks before the next selection.
                offer(idx)
        return assigned
