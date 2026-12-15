from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SementError(Exception):
    code = "E_ERROR"

    def __init__(self, message: str = "", code: str | None = None):
        self.code = code or self.code
        super().__init__(f"{self.code}: {message}" if message else self.code)


class CodedError(SementError):
    pass


class NoTargetError(SementError):
    code = "E_NO_TARGET"


class AmbiguousError(SementError):
    code = "E_AMBIGUOUS"


class StalePlanError(SementError):
    code = "E_STALE_PLAN"


class ProviderMissingError(SementError):
    code = "E_PROVIDER_MISSING"


class ProviderFailedError(SementError):
    code = "E_PROVIDER_FAILED"


class LowConfidenceError(SementError):
    code = "E_LOW_CONFIDENCE"


class InvalidScaleError(SementError, ValueError):
    code = "E_INVALID_SCALE"


class InvalidRegionError(SementError, ValueError):
    code = "E_INVALID_REGION"


# Code-named aliases: the exception classes themselves, so both
# `pytest.raises(E_NO_TARGET)` and `exc.code == "E_NO_TARGET"` work.
E_NO_TARGET = NoTargetError
E_AMBIGUOUS = AmbiguousError
E_STALE_PLAN = StalePlanError
E_PROVIDER_MISSING = ProviderMissingError
E_PROVIDER_FAILED = ProviderFailedError
E_LOW_CONFIDENCE = LowConfidenceError
NoTarget = NoTargetError
Ambiguous = AmbiguousError
StalePlan = StalePlanError
ProviderMissing = ProviderMissingError
ProviderFailed = ProviderFailedError
LowConfidence = LowConfidenceError

SEED_LABELS: set[str] = {
    "shirt", "t-shirt", "tshirt", "blouse", "top", "tank top", "sweater", "hoodie",
    "jacket", "coat", "blazer", "vest", "dress", "gown", "skirt", "pants",
    "trousers", "jeans", "shorts", "leggings", "tights", "suit", "uniform",
    "robe", "cloak", "cape", "scarf", "tie", "hat", "cap", "helmet", "hood",
    "gloves", "glove", "shoes", "shoe", "boots", "boot", "sneakers", "sandal",
    "sandals", "belt", "glasses", "sunglasses", "earring", "earrings", "necklace",
    "bracelet", "watch", "bag", "backpack", "purse",
    "head", "face", "eye", "eyes", "eyebrow", "eyebrows", "nose", "mouth", "lip",
    "lips", "ear", "ears", "hair", "neck", "shoulder", "shoulders", "arm", "arms",
    "elbow", "forearm", "hand", "hands", "finger", "fingers", "thumb", "torso",
    "chest", "back", "waist", "hip", "hips", "leg", "legs", "thigh", "calf",
    "knee", "ankle", "foot", "feet", "toe", "toes", "body", "skin", "person",
    "man", "woman", "child", "girl", "boy",
    "dog", "cat", "horse", "cow", "pig", "sheep", "goat", "deer", "rabbit",
    "bear", "fox", "wolf", "lion", "tiger", "elephant", "monkey", "bird",
    "duck", "chicken", "owl", "eagle", "fish", "shark", "whale", "dolphin",
    "snake", "lizard", "turtle", "frog", "butterfly", "bee", "tail", "paw",
    "paws", "hoof", "horn", "horns", "fur", "mane", "wing", "wings", "fin",
    "animal", "creature", "beast", "pet",
}

# Configurable seed set: callers may replace/augment this set.
SEED_TERMS = SEED_LABELS
DEFAULT_SEED_LABELS = SEED_LABELS


def is_custom_label(label: str, seed_labels: set[str] | None = None) -> bool:
    seeds = SEED_LABELS if seed_labels is None else seed_labels
    return label.strip().lower() not in {s.strip().lower() for s in seeds}


class _Model(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class Source(_Model):
    blob: str
    width: int
    height: int
    kind: str = "photo"
    rights_note: str = ""


class Character(_Model):
    id: str
    label: str
    bbox: list[int] = Field(default_factory=list)


class Confidence(_Model):
    detection: float | None = None
    label: float | None = None
    mask_iou_pred: float | None = None


class DominantLab(_Model):
    lab: list[float]
    weight: float


# alias names some callers may expect
DominantLabEntry = DominantLab


class Appearance(_Model):
    mean_lab: list[float] | None = None
    dominant_lab: list[DominantLab] = Field(default_factory=list)
    lum_mean: float | None = None
    lum_std: float | None = None


class Provenance(_Model):
    source: str = "manual"
    provider_id: str = "manual"
    provider_version: str = "1"
    params_hash: str = ""
    op_id: str | None = None


class Region(_Model):
    id: str
    character_id: str | None = None
    label: str
    custom: bool = False
    mask_blob: str
    bbox: list[int] = Field(default_factory=list)
    depth_rank: int = 0
    visible: bool = True
    occluded_by: list[str] = Field(default_factory=list)
    confidence: Confidence = Field(default_factory=Confidence)
    appearance: Appearance | None = None
    stale: bool = False
    provenance: Provenance = Field(default_factory=Provenance)


class Landmark(_Model):
    id: str
    character_id: str | None = None
    name: str
    x: float
    y: float
    visible: bool = True
    confidence: float | None = None


class Relation(_Model):
    type: Literal["PART_OF", "OCCLUDES"]
    from_: str = Field(..., alias="from")
    to: str

    @model_validator(mode="before")
    @classmethod
    def _accept_from_id(cls, data: Any) -> Any:
        if isinstance(data, dict) and "from_" not in data and "from" not in data:
            if "from_id" in data:
                data = dict(data)
                data["from"] = data.pop("from_id")
        return data

    @property
    def from_id(self) -> str:  # type: ignore[override]
        return self.from_

    @from_id.setter
    def from_id(self, value: str) -> None:
        self.from_ = value


class OpRecord(_Model):
    index: int
    type: str
    plan_hash: str = ""
    input_blob: str | None = None
    output_blob: str | None = None
    affected_blob: str | None = None
    uncertainty_blob: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = None
    providers_used: list[str] = Field(default_factory=list)
    degraded: bool = False
    metrics: dict[str, Any] = Field(default_factory=dict)
    ts: str = ""

    @property
    def input_hash(self) -> str | None:
        return self.input_blob

    @property
    def output_hash(self) -> str | None:
        return self.output_blob

    @property
    def affected_hash(self) -> str | None:
        return self.affected_blob

    @property
    def uncertainty_hash(self) -> str | None:
        return self.uncertainty_blob


class ProjectManifest(_Model):
    schema_version: int = 1
    project_id: str
    source: Source
    characters: list[Character] = Field(default_factory=list)
    regions: list[Region] = Field(default_factory=list)
    landmarks: list[Landmark] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    analyses: list[dict[str, Any]] = Field(default_factory=list)
    ops: list[OpRecord] = Field(default_factory=list)
    head_op: int = -1


Manifest = ProjectManifest
Project = ProjectManifest
