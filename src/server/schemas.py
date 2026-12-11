"""Management API wire types. Original predictions are immutable after ingest."""

import math
import re
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> str:
    return utc_text(datetime.now(timezone.utc))


def utc_text(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("a UTC offset is required")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def device_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value) or value.endswith("."):
        raise ValueError("invalid device ID")
    if re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", value.split(".")[0]):
        raise ValueError("reserved device ID")
    return value


def taxonomy_id(value: str) -> str:
    if not value.strip() or value.strip() != value:
        raise ValueError("taxonomy IDs must be nonempty and have no surrounding whitespace")
    return value


Species = Annotated[str, Field(min_length=1, max_length=256), AfterValidator(taxonomy_id)]
Identity = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
ReviewStatus = Literal["approved", "corrected", "misclassified", "non_bird"]
Status = Literal["pending", "downloading", "validating", "activating", "active", "failed", "rolled_back"]


class Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Prediction(Wire):
    species_id: Species
    name: str | None = Field(default=None, max_length=256)
    confidence: Score


class OnnxCpuExecution(Wire):
    executor: Literal["onnxruntime"]
    provider: Literal["CPUExecutionProvider"]


class TensorRTExecution(Wire):
    executor: Literal["tensorrt"]
    requested_precision: Literal["fp32", "fp16"]
    engine_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class PyTorchExecution(Wire):
    executor: Literal["pytorch"]
    device: Annotated[str, Field(pattern=r"^(cpu|cuda(:[0-9]+)?)$")]
    precision: Literal["fp32"]


Execution = Annotated[OnnxCpuExecution | TensorRTExecution | PyTorchExecution, Field(discriminator="executor")]


class Observation(Wire):
    observation_id: UUID
    device_id: str
    started_at: datetime
    ended_at: datetime
    created_at: datetime
    predicted_species_id: Species | None
    confidence: Score
    top_k_predictions: list[Prediction] = Field(min_length=1)
    detector_id: Identity
    detector_version: Identity
    classifier_id: Identity
    classifier_version: Identity
    frame_count: int = Field(ge=1)
    inference_runtime: dict[Literal["detector", "classifier"], Execution] | None = Field(default=None, min_length=1)

    _device = field_validator("device_id")(device_name)

    @model_validator(mode="after")
    def check_event(self):
        for timestamp in (self.started_at, self.ended_at, self.created_at):
            utc_text(timestamp)
        if self.ended_at < self.started_at:
            raise ValueError("ended_at precedes started_at")
        top = self.top_k_predictions[0]
        if self.predicted_species_id is not None and self.predicted_species_id != top.species_id:
            raise ValueError("predicted_species_id must match the top prediction or be null")
        if not math.isclose(self.confidence, top.confidence, abs_tol=1e-6):
            raise ValueError("confidence must match the top prediction")
        ids = {item.species_id for item in self.top_k_predictions}
        if len(ids) != len(self.top_k_predictions):
            raise ValueError("duplicate taxonomy ID in predictions")
        if any(a.confidence < b.confidence for a, b in zip(self.top_k_predictions, self.top_k_predictions[1:])):
            raise ValueError("predictions must be ordered by descending confidence")
        return self

    def metadata(self) -> dict:
        result = self.model_dump(mode="json")
        if self.inference_runtime is None:
            # Preserve the exact metadata compared on a replay of a pre-upgrade upload.
            del result["inference_runtime"]
        for field in ("started_at", "ended_at", "created_at"):
            result[field] = utc_text(getattr(self, field))
        return result


class Review(Wire):
    status: ReviewStatus
    species_id: Species | None = None
    note: str | None = Field(default=None, max_length=2048)

    @model_validator(mode="after")
    def check_correction(self):
        if self.status == "corrected" and not self.species_id:
            raise ValueError("corrected reviews require a species_id")
        if self.status != "corrected" and self.species_id is not None:
            raise ValueError("species_id is only accepted for a corrected review")
        return self


class Heartbeat(Wire):
    device_id: str
    pending_count: int = Field(ge=0)
    detector_id: Identity | None = None
    detector_version: Identity | None = None
    classifier_id: Identity | None = None
    classifier_version: Identity | None = None
    metrics: dict[str, float | int] = Field(default_factory=dict)

    _device = field_validator("device_id")(device_name)


class Desired(Wire):
    detector: str | None
    classifier: str | None


class Actual(Desired):
    revision: int = Field(ge=0)
    status: Status
    error: str | None = Field(default=None, max_length=4096)

    @model_validator(mode="after")
    def check_report(self):
        if self.status in {"failed", "rolled_back"} and not (self.error or "").strip():
            raise ValueError("a deployment failure report requires an error description")
        if self.status == "active" and (not self.detector or not self.classifier or self.error is not None):
            raise ValueError("an active deployment requires both model keys and no error")
        return self
