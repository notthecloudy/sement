from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .appearance import compute_appearance
from .composite import composite, feather_mask, outside_diff, to_bool_mask
from .ops.color import recolour
from .ops.inpaint_classical import inpaint_classical
from .ops.warp import destination_footprint, warp_stretch
from .providers.manual import ManualProvider
from .registry import PROVIDER_ALIASES, canonical_provider_id, get_provider, get_provider_info, is_available
from .schema import (
    AmbiguousError,
    Appearance,
    Character,
    Confidence,
    InvalidRegionError,
    LowConfidenceError,
    NoTargetError,
    ProjectManifest,
    Provenance,
    ProviderFailedError,
    ProviderMissingError,
    Region,
    StalePlanError,
    is_custom_label,
)
from .store import CASStore, init_project, load_project, save_project

OP_ALIASES = {
    "recolour": "color", "recolor": "color", "colour": "color", "color": "color",
    "warp": "warp", "stretch": "warp",
    "fill": "fill", "inpaint": "fill",
}
DEFAULT_PROVIDER = {"color": "core-color", "warp": "core-warp", "fill": "classical-telea"}
PROVIDER_KINDS = {
    "color": {"core-color", "color"},
    "warp": {"core-warp", "warp"},
    "fill": {"classical-telea", "lama-onnx", "sd-inpaint", "inpaint"},
}
DEFAULT_FEATHER = {"color": 2.0, "warp": 3.0, "fill": 2.0}
CONFIDENCE_GATE = 0.45


def _req_get(req, *names, default=None):
    if isinstance(req, dict):
        for n in names:
            if n in req and req[n] is not None:
                return req[n]
        return default
    for n in names:
        if hasattr(req, n):
            v = getattr(req, n)
            if v is not None:
                return v
    return default


def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def _sha(obj) -> str:
    return hashlib.sha256(_canonical_json(obj).encode()).hexdigest()


def encode_png(arr: np.ndarray) -> bytes:
    ok, enc = cv2.imencode(".png", arr)
    if not ok:
        raise ProviderFailedError("failed to encode PNG")
    return enc.tobytes()


def decode_image(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ProviderFailedError("cannot decode image blob")
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr


def decode_mask(data: bytes, shape: tuple[int, int] | None = None) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ProviderFailedError("cannot decode mask blob")
    if arr.ndim == 3:
        arr = arr[:, :, 0] if arr.shape[2] != 4 else arr[:, :, 3]
    return to_bool_mask(arr, shape)


@dataclass
class PlanRequest:
    op: str
    region_id: str | None = None
    character_id: str | None = None
    label: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    confirm_low_confidence: bool = False
    provider_id: str | None = None
    seed: int | None = None


@dataclass
class Plan:
    plan_id: str
    op_type: str
    region_id: str
    character_id: str | None
    label: str | None
    params: dict[str, Any]
    provider_id: str
    confirm_low_confidence: bool
    seed: int | None
    head_op: int
    input_blob: str
    plan_hash: str
    affected_fraction: float = 0.0
    mask_pixels: int = 0

    @property
    def type(self) -> str:
        return self.op_type

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        fields = {k: d[k] for k in (
            "plan_id", "op_type", "region_id", "character_id", "label", "params",
            "provider_id", "confirm_low_confidence", "seed", "head_op",
            "input_blob", "plan_hash",
        ) if k in d}
        fields.setdefault("op_type", d.get("type", ""))
        fields.setdefault("params", {})
        fields.setdefault("provider_id", "")
        fields.setdefault("confirm_low_confidence", False)
        fields.setdefault("head_op", -1)
        fields.setdefault("input_blob", "")
        fields.setdefault("plan_hash", d.get("plan_id", ""))
        fields.setdefault("affected_fraction", d.get("affected_fraction", 0.0))
        fields.setdefault("mask_pixels", d.get("mask_pixels", 0))
        return cls(**fields)

    def to_dict(self) -> dict:
        return {
            "plan_id": self.plan_id, "op_type": self.op_type, "type": self.op_type,
            "region_id": self.region_id, "character_id": self.character_id,
            "label": self.label, "params": self.params,
            "provider_id": self.provider_id,
            "confirm_low_confidence": self.confirm_low_confidence,
            "seed": self.seed, "head_op": self.head_op,
            "input_blob": self.input_blob, "plan_hash": self.plan_hash,
            "affected_fraction": self.affected_fraction,
            "mask_pixels": self.mask_pixels,
        }


@dataclass
class Result:
    result_id: str
    plan_id: str
    plan_hash: str
    op_type: str
    region_id: str
    params: dict[str, Any]
    seed: int | None
    head_op: int  # head_op snapshot the plan was built against
    input_blob: str
    preview_blob: str
    candidate_blob: str
    affected_blob: str | None
    uncertainty_blob: str | None
    metrics: dict[str, Any]
    degraded: bool
    actual_provider: str
    providers_used: list[str] = field(default_factory=list)

    @property
    def type(self) -> str:
        return self.op_type

    @property
    def output_blob(self) -> str:
        return self.preview_blob

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)

    def to_dict(self) -> dict:
        return {
            "result_id": self.result_id, "plan_id": self.plan_id,
            "plan_hash": self.plan_hash, "op_type": self.op_type, "type": self.op_type,
            "region_id": self.region_id, "params": self.params, "seed": self.seed,
            "head_op": self.head_op, "input_blob": self.input_blob,
            "preview_blob": self.preview_blob, "candidate_blob": self.candidate_blob,
            "affected_blob": self.affected_blob,
            "uncertainty_blob": self.uncertainty_blob,
            "metrics": self.metrics, "degraded": self.degraded,
            "actual_provider": self.actual_provider,
            "providers_used": self.providers_used or [self.actual_provider],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Result":
        return cls(
            result_id=d.get("result_id") or uuid.uuid4().hex,
            plan_id=d.get("plan_id", ""),
            plan_hash=d.get("plan_hash", ""),
            op_type=d.get("op_type") or d.get("type", ""),
            region_id=d.get("region_id", ""),
            params=d.get("params") or {},
            seed=d.get("seed"),
            head_op=int(d.get("head_op", -1)),
            input_blob=d.get("input_blob", ""),
            preview_blob=d.get("preview_blob") or d.get("output_blob", ""),
            candidate_blob=d.get("candidate_blob", ""),
            affected_blob=d.get("affected_blob"),
            uncertainty_blob=d.get("uncertainty_blob"),
            metrics=d.get("metrics") or {},
            degraded=bool(d.get("degraded", False)),
            actual_provider=d.get("actual_provider", ""),
            providers_used=d.get("providers_used") or [],
        )


class Engine:
    def __init__(self, project_dir: str | Path, manifest: ProjectManifest | None = None):
        self.project_dir = Path(project_dir)
        self.store = CASStore(self.project_dir)
        self.manifest = manifest if manifest is not None else load_project(self.project_dir)

    # --- construction / persistence ---
    @classmethod
    def create(cls, project_dir, image_path, kind="photo", rights_note="") -> "Engine":
        init_project(project_dir, image_path, kind=kind, rights_note=rights_note)
        return cls(project_dir)

    init_project = create
    create_project = create

    @property
    def head_op(self) -> int:
        return self.manifest.head_op

    def save(self) -> None:
        save_project(self.project_dir, self.manifest)

    def reload(self) -> "Engine":
        self.manifest = load_project(self.project_dir)
        return self

    # --- images ---
    def current_image_bytes(self) -> bytes:
        if self.manifest.head_op < 0:
            return self.store.get_bytes(self.manifest.source.blob)
        op = self.manifest.ops[self.manifest.head_op]
        return self.store.get_bytes(op.output_blob)

    def current_image(self) -> bytes:
        return self.current_image_bytes()

    def current_array(self) -> np.ndarray:
        return decode_image(self.current_image_bytes())

    def source_array(self) -> np.ndarray:
        return decode_image(self.store.get_bytes(self.manifest.source.blob))

    def region_mask(self, region: Region, shape=None) -> np.ndarray:
        return decode_mask(self.store.get_bytes(region.mask_blob), shape)

    def get_region(self, region_id: str) -> Region | None:
        for r in self.manifest.regions:
            if r.id == region_id:
                return r
        return None

    # --- import masks ---
    def import_masks(self, masks_json) -> list[Region]:
        image = self.current_array()
        provider = ManualProvider()
        existing = [r.id for r in self.manifest.regions]
        regions = provider.import_masks(
            masks_json, store=self.store, image=image,
            existing_ids=existing, start_index=len(existing) + 1,
        )
        char_ids = {c.id for c in self.manifest.characters}
        new_chars: dict[str, Character] = {}
        for r in regions:
            if r.character_id and r.character_id not in char_ids and r.character_id not in new_chars:
                new_chars[r.character_id] = Character(id=r.character_id, label=r.character_id, bbox=list(r.bbox))
            elif r.character_id in new_chars and r.bbox:
                c = new_chars[r.character_id]
                if c.bbox:
                    c.bbox = [min(c.bbox[0], r.bbox[0]), min(c.bbox[1], r.bbox[1]),
                              max(c.bbox[2], r.bbox[2]), max(c.bbox[3], r.bbox[3])]
        self.manifest.characters.extend(new_chars.values())
        self.manifest.regions.extend(regions)
        self.save()
        return regions

    import_masks_json = import_masks

    # --- ML analysis (segment provider -> regions) ---
    def analyse(self, labels=None, provider_id=None, threshold=0.25,
                provider=None, **kwargs):
        """Run a segment provider on the head image; replace regions with result.

        Single-figure assumption: all new regions attach to the first
        character (created if none). Previous regions are snapshotted in the
        analyses record, so replacing them stays recoverable via CAS blobs.
        Raises ProviderMissingError before any writes when unavailable.
        """
        if labels is None:
            labels = kwargs.get("prompts") or kwargs.get("prompt")
        if isinstance(labels, str):
            labels = [p.strip() for p in labels.split(",")]
        label_list = [str(x).strip() for x in (labels or []) if str(x).strip()]
        if not label_list:
            raise ValueError("analyse requires at least one label")

        pid = provider_id or kwargs.get("provider") or "grounding-sam"
        if provider is not None:
            pid = str(getattr(getattr(provider, "info", None), "id", None) or pid)
        pid = canonical_provider_id(str(pid))
        if provider is None:
            info = get_provider_info(pid)
            if info is None or info.status != "available" or info.kind != "segment":
                reason = info.reason if info else "unknown provider"
                raise ProviderMissingError(f"provider {pid!r} unavailable: {reason}")
            provider = get_provider(pid)
            if provider is None:
                raise ProviderMissingError(f"provider {pid!r} unavailable: {reason}")

        image = self.current_array()
        items = provider.segment(image, label_list, threshold=float(threshold))
        if items is None:
            items = []

        existing_char = self.manifest.characters[0] if self.manifest.characters else None
        char_id = existing_char.id if existing_char else f"character-{uuid.uuid4().hex[:12]}"

        regions: list[Region] = []
        used: set[str] = set()
        for i, item in enumerate(items):
            if isinstance(item, Region):
                region = item
                if region.mask_blob and self.store.exists(region.mask_blob):
                    try:
                        mask = self.region_mask(region, image.shape[:2])
                        if mask.any():
                            region.appearance = Appearance(
                                **compute_appearance(image, mask.astype(np.uint8) * 255))
                    except Exception:
                        pass
            elif hasattr(item, "mask_bytes") and hasattr(item, "label"):
                mask_u8 = np.asarray(item.mask)
                if mask_u8.ndim == 3:
                    mask_u8 = mask_u8[:, :, 0]
                if not (mask_u8 > 0).any():
                    continue
                blob = self.store.put_bytes(bytes(item.mask_bytes))
                bbox = [int(v) for v in (item.bbox or [])]
                if len(bbox) != 4:
                    ys, xs = np.where(mask_u8 > 0)
                    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                prov = getattr(item, "provenance", None) or Provenance(
                    source="model", provider_id=pid, provider_version="1",
                    params_hash=hashlib.sha256(bytes(item.mask_bytes)).hexdigest(),
                )
                region = Region(
                    id=getattr(item, "region_id", None) or f"region-{i + 1}",
                    character_id=char_id,
                    label=str(item.label),
                    custom=is_custom_label(str(item.label)),
                    mask_blob=blob,
                    bbox=bbox,
                    depth_rank=0,
                    visible=True,
                    occluded_by=[],
                    confidence=getattr(item, "confidence", None) or Confidence(),
                    appearance=Appearance(**compute_appearance(image, mask_u8)),
                    stale=False,
                    provenance=prov,
                )
            else:
                continue
            region.character_id = char_id
            region.stale = False
            rid = region.id
            if rid in used:
                suffix = 1
                while f"{rid}-{suffix}" in used:
                    suffix += 1
                rid = f"{rid}-{suffix}"
                region.id = rid
            used.add(rid)
            regions.append(region)

        warnings: list[str] = []
        created_labels = {r.label for r in regions}
        for lab in label_list:
            if lab not in created_labels and lab.rstrip(".") not in created_labels:
                warnings.append(
                    f"label {lab!r} produced no region (below threshold or empty mask)")
        if regions:
            warnings.append(
                "single-figure assumption: all regions attached to the first character")

        union_bbox: list[int] = []
        if regions:
            union_bbox = [
                min(r.bbox[0] for r in regions if r.bbox),
                min(r.bbox[1] for r in regions if r.bbox),
                max(r.bbox[2] for r in regions if r.bbox),
                max(r.bbox[3] for r in regions if r.bbox),
            ] if all(r.bbox for r in regions) else list(regions[0].bbox)

        previous = self.manifest.regions
        if existing_char is not None:
            if union_bbox:
                existing_char.bbox = union_bbox
        elif regions:
            self.manifest.characters.append(
                Character(id=char_id, label="character", bbox=union_bbox))
            existing_char = self.manifest.characters[-1]

        record = {
            "provider_id": pid,
            "labels": label_list,
            "region_ids": [r.id for r in regions],
            "ts": datetime.now(timezone.utc).isoformat(),
            "threshold": float(threshold),
            "character_id": char_id if regions else None,
            "regions": [r.model_dump(by_alias=True, mode="json") for r in regions],
            "replaced_regions": [r.model_dump(by_alias=True, mode="json") for r in previous],
            "warnings": warnings,
        }
        self.manifest.regions = regions
        self.manifest.analyses.append(record)
        self.save()
        return {
            "provider": pid,
            "provider_id": pid,
            "labels": label_list,
            "regions": regions,
            "region_ids": [r.id for r in regions],
            "warnings": warnings,
            "analysis": record,
            "character_id": char_id if regions else None,
        }

    analyze = analyse

    # --- planning ---
    def _resolve_head_state(self, head_state):
        if head_state is None:
            return self.manifest.head_op
        if isinstance(head_state, bool):
            return self.manifest.head_op
        if isinstance(head_state, int):
            return head_state
        if isinstance(head_state, dict):
            if "head_op" in head_state:
                return int(head_state["head_op"])
            return self.manifest.head_op
        if hasattr(head_state, "head_op"):
            return int(head_state.head_op)
        return self.manifest.head_op

    def _select_region(self, region_id, character_id, label) -> Region:
        if region_id:
            region = self.get_region(str(region_id))
            if region is None:
                raise NoTargetError(f"no region with id {region_id!r}")
            return region
        if character_id is None and label is None:
            raise NoTargetError("selector needs region_id, or character_id/label")
        matches = []
        for r in self.manifest.regions:
            if character_id is not None and r.character_id != character_id:
                continue
            if label is not None and r.label.strip().lower() != str(label).strip().lower():
                continue
            matches.append(r)
        if not matches:
            raise NoTargetError(
                f"no region matches character_id={character_id!r} label={label!r}"
            )
        if len(matches) > 1:
            raise AmbiguousError(
                f"{len(matches)} regions match selector; use --region to disambiguate"
            )
        return matches[0]

    def build_plan(self, request, head_state=None, **kwargs) -> Plan:
        if kwargs:
            merged = {}
            if isinstance(request, dict):
                merged.update(request)
            elif isinstance(request, PlanRequest):
                merged = {
                    "op": request.op, "region_id": request.region_id,
                    "character_id": request.character_id, "label": request.label,
                    "params": request.params,
                    "confirm_low_confidence": request.confirm_low_confidence,
                    "provider_id": request.provider_id, "seed": request.seed,
                }
            merged.update(kwargs)
            request = merged
        if head_state is None:
            head_state = _req_get(request, "head_state", "expected_head", default=None)

        expected_head = self._resolve_head_state(head_state)
        if expected_head != self.manifest.head_op:
            raise StalePlanError(
                f"plan built at head_op={expected_head}, project at head_op={self.manifest.head_op}"
            )

        op_raw = str(_req_get(request, "op", "type", "operation", default="") or "")
        op_type = OP_ALIASES.get(op_raw.strip().lower())
        if op_type is None:
            raise ProviderFailedError(f"unknown op {op_raw!r}")

        region_id = _req_get(request, "region_id", "region", "id")
        character_id = _req_get(request, "character_id", "character")
        label = _req_get(request, "label")
        region = self._select_region(region_id, character_id, label)

        if region.stale:
            raise StalePlanError(f"region {region.id!r} is stale; re-import its mask first")

        confirm = bool(_req_get(request, "confirm_low_confidence", "confirm", default=False))
        conf = region.confidence
        vals = [conf.detection, conf.label]
        if not confirm and not all(v is None for v in vals):
            if any(v is not None and v < CONFIDENCE_GATE for v in vals):
                raise LowConfidenceError(
                    f"region {region.id!r} confidence below {CONFIDENCE_GATE} "
                    f"(detection={conf.detection}, label={conf.label}); pass confirm_low_confidence"
                )

        params: dict[str, Any] = {}
        raw_params = _req_get(request, "params", "parameters", default=None)
        if isinstance(raw_params, dict):
            params.update(raw_params)
        elif raw_params is not None:
            params["_raw"] = str(raw_params)
        # top-level convenience keys fold into params
        for key in ("target_hex", "target", "strength", "feather_px", "anchor", "tip",
                    "target_tip", "hole_fill", "radius",
                    "prompt", "negative_prompt", "steps", "guidance"):
            v = _req_get(request, key)
            if v is not None and key not in params:
                params[key] = v
        if "feather_px" not in params:
            params["feather_px"] = DEFAULT_FEATHER[op_type]

        provider_id = str(
            _req_get(request, "provider_id", "provider", default=None)
            or DEFAULT_PROVIDER[op_type]
        )
        provider_id = PROVIDER_ALIASES.get(provider_id, provider_id)
        # Plan-time pixel_art refusal for the generative provider (the provider
        # also refuses pixel_art itself; this layer fires first when kind is known).
        if provider_id == "sd-inpaint" and (
            self.manifest.source.kind == "pixel_art"
            or params.get("kind") == "pixel_art"
            or params.get("image_kind") == "pixel_art"
            or params.get("source_kind") == "pixel_art"
            or params.get("pixel_art")
        ):
            raise ValueError(
                "sd-inpaint refuses pixel_art sources: generative inpainting would "
                "destroy pixel_art fidelity; use a classical fill instead"
            )
        info = get_provider_info(provider_id)
        if info is None or info.status != "available" or info.kind not in PROVIDER_KINDS[op_type]:
            reason = info.reason if info else "unknown provider"
            raise ProviderMissingError(f"provider {provider_id!r} unavailable: {reason}")

        seed = _req_get(request, "seed", default=None)
        if seed is None:
            seed = params.get("seed", 0)
        seed = int(seed) if seed is not None else None

        # affected-area gate on the raw region mask
        shape = (self.manifest.source.height, self.manifest.source.width)
        mask = self.region_mask(region, shape)
        total = int(mask.size)
        count = int(mask.sum())
        fraction = count / total if total else 0.0
        if count == 0 or fraction > 0.95:
            raise InvalidRegionError(
                f"affected area invalid for region {region.id!r}: "
                f"{count}/{total} px ({fraction:.3f}); must be >0 and <=95%"
            )

        input_blob = self._head_blob()
        plan_hash = _sha({
            "op": op_type, "region_id": region.id, "params": params,
            "provider_id": provider_id, "head_op": self.manifest.head_op,
            "input_blob": input_blob, "seed": seed,
        })
        return Plan(
            plan_id=plan_hash[:16],
            op_type=op_type,
            region_id=region.id,
            character_id=region.character_id,
            label=region.label,
            params=params,
            provider_id=provider_id,
            confirm_low_confidence=confirm,
            seed=seed,
            head_op=self.manifest.head_op,
            input_blob=input_blob,
            plan_hash=plan_hash,
            affected_fraction=float(fraction),
            mask_pixels=count,
        )

    # convenience builders
    def plan_recolour(self, target_hex, region_id=None, label=None, character_id=None,
                      strength=1.0, feather_px=2.0, **kw) -> Plan:
        return self.build_plan({
            "op": "color", "region_id": region_id, "character_id": character_id,
            "label": label, "provider_id": kw.pop("provider_id", None),
            "confirm_low_confidence": kw.pop("confirm_low_confidence", False),
            "seed": kw.pop("seed", None),
            "params": {"target_hex": target_hex, "strength": strength, "feather_px": feather_px},
        }, **kw)

    def _head_blob(self) -> str:
        if self.manifest.head_op < 0:
            return self.manifest.source.blob
        return self.manifest.ops[self.manifest.head_op].output_blob

    # --- execution ---
    def execute_plan(self, plan) -> Result:
        if isinstance(plan, dict):
            plan = Plan.from_dict(plan)
        if plan.head_op != self.manifest.head_op:
            raise StalePlanError(
                f"plan built at head_op={plan.head_op}, project at head_op={self.manifest.head_op}"
            )
        region = self.get_region(plan.region_id)
        if region is None:
            raise NoTargetError(f"region {plan.region_id!r} no longer exists")
        if region.stale:
            raise StalePlanError(f"region {region.id!r} is stale")

        image = self.current_array()
        shape = image.shape[:2]
        mask = self.region_mask(region, shape)
        params = dict(plan.params)
        uncertainty = None
        metrics: dict[str, Any] = {}

        if plan.op_type == "color":
            candidate, _, metrics = recolour(image, mask, params)
            affected_raw = mask
        elif plan.op_type == "warp":
            warp_params = dict(params)
            warp_params.setdefault("kind", self.manifest.source.kind)
            candidate, uncertainty, metrics = warp_stretch(image, mask, warp_params)
            footprint = destination_footprint(mask, warp_params)
            affected_raw = footprint | mask
        elif plan.op_type == "fill":
            if plan.provider_id == "lama-onnx":
                provider = get_provider("lama-onnx")
                if provider is None:
                    info = get_provider_info("lama-onnx")
                    reason = info.reason if info else "unknown provider"
                    raise ProviderMissingError(f"provider 'lama-onnx' unavailable: {reason}")
                fill_params = dict(params)
                fill_params.setdefault("kind", self.manifest.source.kind)
                candidate, _, metrics = provider.inpaint(image, mask, fill_params)
            elif plan.provider_id == "sd-inpaint":
                provider = get_provider("sd-inpaint")
                if provider is None:
                    info = get_provider_info("sd-inpaint")
                    reason = info.reason if info else "unknown provider"
                    raise ProviderMissingError(f"provider 'sd-inpaint' unavailable: {reason}")
                fill_params = dict(params)
                fill_params.setdefault("kind", self.manifest.source.kind)
                if plan.seed is not None:
                    fill_params.setdefault("seed", plan.seed)
                candidate, _, metrics = provider.inpaint(image, mask, fill_params)
            else:
                candidate, _, metrics = inpaint_classical(image, mask, params)
            affected_raw = mask
        else:  # pragma: no cover - guarded in build_plan
            raise ProviderFailedError(f"unknown op {plan.op_type!r}")

        feather_px = float(params.get("feather_px", DEFAULT_FEATHER[plan.op_type]))
        affected, alpha = feather_mask(affected_raw, feather_px)
        composited = composite(image, candidate, affected, alpha)
        check = outside_diff(image, composited, affected)
        if check["max_absdiff"] != 0:
            raise ProviderFailedError(
                f"composite breached outside affected area: {check}"
            )

        metrics = dict(metrics)
        metrics.setdefault("degraded", False)
        metrics["outside_diff"] = check
        metrics["affected_pixels"] = int(affected.sum())
        metrics["affected_fraction"] = float(affected.mean()) if affected.size else 0.0

        preview_blob = self.store.put_bytes(encode_png(composited))
        candidate_blob = self.store.put_bytes(encode_png(candidate))
        affected_blob = self.store.put_bytes(encode_png((affected.astype(np.uint8)) * 255))
        uncertainty_blob = None
        if uncertainty is not None and np.asarray(uncertainty).any():
            uncertainty_blob = self.store.put_bytes(
                encode_png(to_bool_mask(uncertainty, shape).astype(np.uint8) * 255)
            )

        return Result(
            result_id=uuid.uuid4().hex,
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            op_type=plan.op_type,
            region_id=plan.region_id,
            params=params,
            seed=plan.seed,
            head_op=plan.head_op,
            input_blob=plan.input_blob,
            preview_blob=preview_blob,
            candidate_blob=candidate_blob,
            affected_blob=affected_blob,
            uncertainty_blob=uncertainty_blob,
            metrics=metrics,
            degraded=bool(metrics.get("degraded", False)),
            actual_provider=plan.provider_id,
            providers_used=[plan.provider_id],
        )

    # preview = build+execute without committing
    def preview(self, request, head_state=None, **kwargs) -> Result:
        return self.execute_plan(self.build_plan(request, head_state, **kwargs))

    # --- pending (cross-invocation previews) ---
    @property
    def pending_path(self) -> Path:
        return self.project_dir / "pending.json"

    def _load_pending(self) -> dict:
        if not self.pending_path.exists():
            return {}
        try:
            data = json.loads(self.pending_path.read_text())
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    def _save_pending(self, pending: dict) -> None:
        from .store import _atomic_write_bytes

        if pending:
            _atomic_write_bytes(
                self.pending_path,
                (json.dumps(pending, indent=2, sort_keys=True) + "\n").encode(),
            )
        else:
            self.pending_path.unlink(missing_ok=True)

    def save_pending(self, result: Result) -> str:
        pending = self._load_pending()
        pending[result.result_id] = result.to_dict()
        self._save_pending(pending)
        return result.result_id

    def load_pending(self, result_id: str) -> Result:
        pending = self._load_pending()
        if result_id not in pending:
            raise NoTargetError(f"no pending result {result_id!r}")
        return Result.from_dict(pending[result_id])

    def list_pending(self) -> list[dict]:
        return list(self._load_pending().values())

    def _drop_pending(self, result_id: str) -> None:
        pending = self._load_pending()
        if result_id in pending:
            del pending[result_id]
            self._save_pending(pending)

    # --- commit / reject ---
    def commit(self, result) -> Any:
        if isinstance(result, dict):
            result = Result.from_dict(result)
        if result.head_op != self.manifest.head_op:
            raise StalePlanError(
                f"result built at head_op={result.head_op}, project at head_op={self.manifest.head_op}"
            )
        # commit-after-undo truncates the redo tail
        del self.manifest.ops[self.manifest.head_op + 1:]

        from .schema import OpRecord

        index = len(self.manifest.ops)
        op = OpRecord(
            index=index,
            type=result.op_type,
            plan_hash=result.plan_hash,
            input_blob=result.input_blob,
            output_blob=result.preview_blob,
            affected_blob=result.affected_blob,
            uncertainty_blob=result.uncertainty_blob,
            params=result.params,
            seed=result.seed,
            providers_used=result.providers_used or [result.actual_provider],
            degraded=bool(result.degraded),
            metrics=result.metrics,
            ts=datetime.now(timezone.utc).isoformat(),
        )
        self.manifest.ops.append(op)
        self.manifest.head_op = index

        if result.op_type == "color":
            region = self.get_region(result.region_id)
            if region is not None:
                region.stale = False
                try:
                    out_img = decode_image(self.store.get_bytes(result.preview_blob))
                    shape = out_img.shape[:2]
                    mask = self.region_mask(region, shape)
                    if mask.any():
                        region.appearance = Appearance(**compute_appearance(out_img, mask))
                except Exception:
                    pass  # appearance is advisory; commit itself must not fail
        else:
            # non-colour ops invalidate geometry/appearance of intersecting regions
            if result.affected_blob:
                try:
                    affected = decode_mask(
                        self.store.get_bytes(result.affected_blob),
                        (self.manifest.source.height, self.manifest.source.width),
                    )
                    for region in self.manifest.regions:
                        rm = self.region_mask(
                            region,
                            (self.manifest.source.height, self.manifest.source.width),
                        )
                        if int((rm & affected).sum()) > 0:
                            region.stale = True
                except Exception:
                    pass

        self.save()
        self._drop_pending(result.result_id)
        return op

    def reject(self, result) -> None:
        """Discard a preview result: drop its unreferenced temp blobs + pending entry."""
        if isinstance(result, (str,)):
            result = self.load_pending(result)
        elif isinstance(result, dict):
            result = Result.from_dict(result)
        referenced: set[str] = {self.manifest.source.blob}
        for r in self.manifest.regions:
            referenced.add(r.mask_blob)
        for op in self.manifest.ops:
            for b in (op.input_blob, op.output_blob, op.affected_blob, op.uncertainty_blob):
                if b:
                    referenced.add(b)
        for b in (result.preview_blob, result.candidate_blob,
                  result.affected_blob, result.uncertainty_blob):
            if b and b not in referenced:
                self.store.delete(b)
        self._drop_pending(result.result_id)

    discard = reject

    # --- history ---
    def undo(self) -> int:
        if self.manifest.head_op > -1:
            self.manifest.head_op -= 1
            self.save()
        return self.manifest.head_op

    def redo(self) -> int:
        if self.manifest.head_op < len(self.manifest.ops) - 1:
            self.manifest.head_op += 1
            self.save()
        return self.manifest.head_op

    def history(self) -> list[dict]:
        return [op.model_dump(by_alias=True, mode="json") for op in self.manifest.ops]


def create_project(project_dir, image_path, kind="photo", rights_note="") -> Engine:
    return Engine.create(project_dir, image_path, kind=kind, rights_note=rights_note)


init_project_engine = create_project
