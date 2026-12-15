from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import mask_ops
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
    DegradedConfirmRequiredError,
    InvalidRegionError,
    NoTargetError,
    OffCanvasError,
    OpRecord,
    ProjectManifest,
    Proposal,
    Provenance,
    ProviderFailedError,
    ProviderMissingError,
    Region,
    Relation,
    StalePlanError,
    is_custom_label,
)
from .store import (
    CASStore,
    ProjectLock,
    _atomic_write_bytes,
    gc_manifest as _gc_manifest,
    genesis_hash,
    init_project,
    load_project,
    op_record_hash,
    save_project,
    verify_manifest as _verify_manifest,
)


def _evict_provider_from_session(provider_id: str) -> None:
    """Best-effort session eviction after a provider call failure (ADR-0009).

    Looks the manager up on the registry module at call time so a swapped
    default manager (tests) is honoured. Never masks the original error.
    """
    try:
        from . import registry as _registry

        manager = getattr(_registry, "default_session_manager", None)
        if manager is not None:
            manager.evict(canonical_provider_id(str(provider_id)))
    except Exception:
        pass


@contextmanager
def _evict_on_provider_error(provider_id: str):
    try:
        yield
    except BaseException:
        _evict_provider_from_session(provider_id)
        raise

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
            "provider_id", "seed", "head_op",
            "input_blob", "plan_hash",
        ) if k in d}
        fields.setdefault("op_type", d.get("type", ""))
        fields.setdefault("params", {})
        fields.setdefault("provider_id", "")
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
    confirm_degraded: bool = False
    actor: str = "user"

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
            "confirm_degraded": bool(self.confirm_degraded),
            "actor": self.actor,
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
            confirm_degraded=bool(d.get("confirm_degraded", False)),
            actor=str(d.get("actor") or "user"),
        )


class _AnalyseResult(list):
    """Proposals list with dict-style access for legacy callers.

    ``result["regions"]``/``["provider"]``/``["warnings"]``/``["analysis"]``
    keep working while iteration/indexing yields Proposal objects.
    """

    def __init__(self, proposals, meta: dict):
        super().__init__(proposals)
        self._meta = meta
        self.warnings = meta.get("warnings", [])
        self.provider_id = meta.get("provider_id")
        self.analysis = meta.get("analysis")

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._meta[key]
        return super().__getitem__(key)

    def get(self, key, default=None):
        if isinstance(key, str):
            return self._meta.get(key, default)
        return default


def _point_xy(value) -> tuple[float, float] | None:
    if isinstance(value, dict) and "x" in value and "y" in value:
        try:
            return float(value["x"]), float(value["y"])
        except (TypeError, ValueError):
            return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    return None


class Engine:
    def __init__(self, project_dir: str | Path, manifest: ProjectManifest | None = None):
        self.project_dir = Path(project_dir)
        self.store = CASStore(self.project_dir)
        self._lock_depth = 0
        self._lock_handle: ProjectLock | None = None
        self.manifest = manifest if manifest is not None else load_project(self.project_dir)
        self._migrate_legacy_pending()

    # --- single-writer lock (reentrant per Engine instance) ---
    @contextmanager
    def _locked(self):
        if self._lock_depth > 0:
            self._lock_depth += 1
            try:
                yield self
            finally:
                self._lock_depth -= 1
            return
        handle = ProjectLock(self.project_dir).acquire()
        self._lock_handle = handle
        self._lock_depth = 1
        try:
            yield self
        finally:
            self._lock_depth = 0
            self._lock_handle = None
            handle.release()

    def locked(self):
        """Context manager holding the project writer lock (for tests/callers)."""
        return self._locked()

    def lock(self):
        return self._locked()

    def acquire_lock(self) -> None:
        if self._lock_depth == 0:
            self._lock_handle = ProjectLock(self.project_dir).acquire()
        self._lock_depth += 1

    def release_lock(self) -> None:
        if self._lock_depth <= 0:
            return
        self._lock_depth -= 1
        if self._lock_depth == 0 and self._lock_handle is not None:
            self._lock_handle.release()
            self._lock_handle = None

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

    def _sync_head_fields(self) -> None:
        head = None
        if 0 <= self.manifest.head_op < len(self.manifest.ops):
            head = self.manifest.ops[self.manifest.head_op]
        self.manifest.head_op_id = head.op_id if head else None
        self.manifest.head_op_hash = (
            head.op_hash if head and head.op_hash
            else genesis_hash(self.manifest.project_id)
        )

    def save(self) -> None:
        with self._locked():
            self._sync_head_fields()
            save_project(self.project_dir, self.manifest)

    def reload(self) -> "Engine":
        self.manifest = load_project(self.project_dir)
        return self

    def verify(self) -> dict:
        # Verify on-disk state (DB authoritative), not cached memory.
        manifest = load_project(self.project_dir)
        return _verify_manifest(
            self.project_dir, manifest, self._load_pending_records()
        )

    def gc(self, dry_run: bool = True) -> dict:
        if dry_run:
            return _gc_manifest(
                self.project_dir, self.manifest,
                self._load_pending_records(), dry_run=True,
            )
        with self._locked():
            return _gc_manifest(
                self.project_dir, self.manifest,
                self._load_pending_records(), dry_run=False,
            )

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

    def get_proposal(self, proposal_id: str) -> Proposal | None:
        for p in self.manifest.proposals:
            if p.id == proposal_id:
                return p
        return None

    def _ensure_character(self, character_id: str | None = None,
                          bbox=None) -> Character:
        if character_id:
            for c in self.manifest.characters:
                if c.id == character_id:
                    return c
            char = Character(
                id=character_id, label="character",
                bbox=list(bbox) if bbox else [],
            )
            self.manifest.characters.append(char)
            return char
        if self.manifest.characters:
            return self.manifest.characters[0]
        char = Character(
            id=uuid.uuid4().hex, label="character",
            bbox=list(bbox) if bbox else [],
        )
        self.manifest.characters.append(char)
        return char

    # --- import masks ---
    def import_masks(self, masks_json) -> list[Region]:
        with self._locked():
            image = self.current_array()
            provider = ManualProvider()
            existing = [r.id for r in self.manifest.regions]
            regions = provider.import_masks(
                masks_json, store=self.store, image=image,
                existing_ids=existing, start_index=len(existing) + 1,
            )
            for r in regions:
                char = self._ensure_character(r.character_id, bbox=r.bbox)
                r.character_id = char.id
                r.status = "accepted"
                r.scope = "character"
                r.derived_from = []
                r.geometry_head_op = self.manifest.head_op
                r.stale = False
            self.manifest.regions.extend(regions)
            self.save()
            return regions

    import_masks_json = import_masks

    # --- ML analysis (segment provider -> proposals only) ---
    def analyse(self, labels=None, provider_id=None, threshold=0.25,
                provider=None, **kwargs):
        """Run a segment provider on the head image; append Proposal drafts.

        Proposals never touch accepted regions. Scores are stored raw
        (label confidence forced None); detection < 0.35 yields a warning
        string only. Raises ProviderMissingError before any writes when
        unavailable.
        """
        with self._locked():
            return self._analyse_locked(labels, provider_id, threshold, provider, **kwargs)

    def _analyse_locked(self, labels=None, provider_id=None, threshold=0.25,
                        provider=None, **kwargs):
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
        via_registry = provider is None
        if provider is None:
            info = get_provider_info(pid)
            if info is None or info.status != "available" or info.kind != "segment":
                reason = info.reason if info else "unknown provider"
                raise ProviderMissingError(f"provider {pid!r} unavailable: {reason}")
            provider = get_provider(pid)
            if provider is None:
                raise ProviderMissingError(f"provider {pid!r} unavailable: {reason}")

        image = self.current_array()
        if via_registry:
            with _evict_on_provider_error(pid):
                items = provider.segment(image, label_list, threshold=float(threshold))
        else:
            items = provider.segment(image, label_list, threshold=float(threshold))
        if items is None:
            items = []

        head_blob = self._head_blob()
        source_head_op = self.manifest.head_op
        proposals: list[Proposal] = []
        warnings: list[str] = []

        for item in items:
            appearance = None
            if isinstance(item, Region):
                if not item.mask_blob or not self.store.exists(item.mask_blob):
                    continue
                try:
                    mask = decode_mask(
                        self.store.get_bytes(item.mask_blob), image.shape[:2])
                    if not mask.any():
                        continue
                    appearance = item.appearance or Appearance(
                        **compute_appearance(image, mask.astype(np.uint8) * 255))
                except Exception:
                    appearance = item.appearance
                prompt = str(item.label or "")
                bbox = list(item.bbox)
                mask_blob = item.mask_blob
                character_id = item.character_id
                conf = item.confidence.model_copy(deep=True) if item.confidence else Confidence()
                base_prov = item.provenance
            elif hasattr(item, "mask_bytes") and hasattr(item, "label"):
                mask_u8 = np.asarray(item.mask)
                if mask_u8.ndim == 3:
                    mask_u8 = mask_u8[:, :, 0]
                if not (mask_u8 > 0).any():
                    continue
                mask_blob = self.store.put_bytes(bytes(item.mask_bytes))
                bbox = [int(v) for v in (item.bbox or [])]
                if len(bbox) != 4:
                    ys, xs = np.where(mask_u8 > 0)
                    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                prompt = str(item.label)
                character_id = getattr(item, "character_id", None)
                conf = getattr(item, "confidence", None) or Confidence()
                conf = conf.model_copy(deep=True) if hasattr(conf, "model_copy") else Confidence(**dict(conf))
                base_prov = getattr(item, "provenance", None)
                try:
                    appearance = Appearance(**compute_appearance(image, mask_u8))
                except Exception:
                    appearance = None
            else:
                continue

            conf.label = None  # new drafts never alias label == detection
            if conf.detection is not None and conf.detection < 0.35:
                warnings.append(
                    f"low detection confidence {conf.detection:.2f} (<0.35) "
                    f"for {prompt!r}: expect manual correction")
            prov = (base_prov.model_copy(deep=True) if isinstance(base_prov, Provenance)
                    else Provenance())
            prov.source = "model"
            prov.provider_id = pid
            prov.provider_version = prov.provider_version or "1"
            if not prov.params_hash:
                prov.params_hash = hashlib.sha256(mask_blob.encode()).hexdigest()
            prov.prompt = prompt
            prov.source_head_op = source_head_op
            prov.source_image_hash = head_blob
            proposals.append(
                Proposal(
                    id=uuid.uuid4().hex,
                    label=None,
                    prompt=prompt,
                    character_id=character_id,
                    scope="character",
                    status="proposal",
                    derived_from=[],
                    mask_blob=mask_blob,
                    bbox=bbox,
                    confidence=conf,
                    appearance=appearance,
                    provenance=prov,
                    source_head_op=source_head_op,
                    source_sha256=head_blob,
                    custom=is_custom_label(prompt),
                )
            )

        created = {p.prompt for p in proposals}
        for lab in label_list:
            if lab not in created and lab.rstrip(".") not in created:
                warnings.append(
                    f"label {lab!r} produced no proposal (below threshold or empty mask)")
        if proposals:
            warnings.append(
                "single-figure assumption: proposals are drafts for the first character")

        record = {
            "provider_id": pid,
            "labels": label_list,
            "proposal_ids": [p.id for p in proposals],
            "region_ids": [p.id for p in proposals],
            "ts": datetime.now(timezone.utc).isoformat(),
            "threshold": float(threshold),
            "warnings": warnings,
        }
        self.manifest.proposals.extend(proposals)
        self.manifest.analyses.append(record)
        self.save()
        meta = {
            "provider": pid,
            "provider_id": pid,
            "labels": label_list,
            "proposals": list(proposals),
            "regions": list(proposals),
            "proposal_ids": [p.id for p in proposals],
            "region_ids": [p.id for p in proposals],
            "warnings": warnings,
            "analysis": record,
            "character_id": proposals[0].character_id if proposals else None,
        }
        return _AnalyseResult(proposals, meta)

    def accept_proposal(self, proposal_id, label=None, actor="user") -> Region:
        with self._locked():
            proposal = self.get_proposal(str(proposal_id))
            if proposal is None or proposal.status != "proposal":
                raise InvalidRegionError(
                    f"no pending proposal with id {proposal_id!r}")
            if proposal.scope == "scene":
                scope = "scene"
                character_id = None
            else:
                scope = "character"
                char = self._ensure_character(
                    proposal.character_id, bbox=proposal.bbox)
                character_id = char.id
            region_label = label or proposal.prompt
            prov = proposal.provenance.model_copy(deep=True)
            prov.source = "ai-proposal"
            prov.proposal_id = proposal.id
            prov.accepted_by = actor
            region = Region(
                id=uuid.uuid4().hex,
                character_id=character_id,
                label=region_label,
                custom=is_custom_label(region_label),
                status="accepted",
                scope=scope,
                derived_from=[proposal.id],
                geometry_head_op=self.manifest.head_op,
                mask_blob=proposal.mask_blob,
                bbox=list(proposal.bbox),
                confidence=proposal.confidence.model_copy(deep=True),
                appearance=proposal.appearance.model_copy(deep=True) if proposal.appearance else None,
                stale=False,
                provenance=prov,
            )
            proposal.status = "accepted"
            self.manifest.regions.append(region)
            self.save()
            return region

    # --- manual mask editing (M1 Lane A) ---
    _MASK_OPS = {
        "brush", "polygon", "lasso", "rectangle", "ellipse", "grow",
        "contract", "feather", "invert", "union", "intersect", "subtract",
        "duplicate", "clear",
    }

    @staticmethod
    def _mask_params_jsonable(value):
        if isinstance(value, dict):
            return {str(k): Engine._mask_params_jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Engine._mask_params_jsonable(v) for v in value]
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    @staticmethod
    def _mask_bbox(fg) -> list[int]:
        ys, xs = np.where(fg)
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    @staticmethod
    def _validate_mask_result(result, op_name: str) -> np.ndarray:
        arr = np.asarray(result)
        fg = arr.astype(bool) if arr.dtype == bool else arr > 127
        if not fg.any():
            raise InvalidRegionError(
                f"mask op {op_name!r} produced an empty mask; refusing")
        if fg.all():
            raise InvalidRegionError(
                f"mask op {op_name!r} produced a full-canvas mask; refusing")
        return fg

    def _mask_appearance(self, result_u8, fallback):
        try:
            fg = np.asarray(result_u8) > 127
            if not fg.any():
                return fallback.model_copy(deep=True) if fallback else None
            return Appearance(**compute_appearance(self.current_array(), fg))
        except Exception:
            return fallback.model_copy(deep=True) if fallback else None

    def _append_history_op(self, op_type, region_id, params, actor, *,
                           input_blob, output_blob, affected_blob=None,
                           stage_blobs=None) -> OpRecord:
        """Append a hash-chained OpRecord and advance head (commit pattern).

        ``output_blob`` stays the head image blob: mask ops do not alter the
        image, and the new mask blob is carried in affected/stage blobs.
        """
        head_before = self._head_record()
        parent_id = head_before.op_id if head_before else None
        parent_hash = (
            head_before.op_hash if head_before and head_before.op_hash
            else genesis_hash(self.manifest.project_id)
        )
        clean_params = self._mask_params_jsonable(dict(params or {}))
        index = len(self.manifest.ops)
        op = OpRecord(
            index=index,
            type=op_type,
            plan_hash=_sha({
                "op": op_type, "region_id": region_id, "params": clean_params,
                "head_op": self.manifest.head_op, "index": index,
            }),
            op_id=uuid.uuid4().hex,
            parent_id=parent_id,
            parent_hash=parent_hash,
            op_hash="",
            catalogue_op=op_type,
            region_id=region_id,
            input_blob=input_blob,
            output_blob=output_blob,
            affected_blob=affected_blob,
            uncertainty_blob=None,
            stage_blobs=dict(stage_blobs or {}),
            params=clean_params,
            seed=None,
            actor=actor,
            confirm_degraded=False,
            providers_used=["manual"],
            degraded=False,
            metrics={},
            ts=datetime.now(timezone.utc).isoformat(),
        )
        op.op_hash = op_record_hash(op)
        self.manifest.ops.append(op)
        self.manifest.head_op = index
        return op

    def _mint_mask_region(self, *, op_name, actor, label, custom, character_id,
                          scope, derived_from, mask_blob, bbox, appearance,
                          confidence, provenance, op_params, visible=True,
                          depth_rank=0, occluded_by=None, stale=False,
                          region_id=None) -> Region:
        """Append a new Region + history op and save. Caller holds the lock
        and has already validated/stored the mask blob."""
        head_blob = self._head_blob()
        region = Region(
            id=region_id or uuid.uuid4().hex,
            character_id=character_id,
            label=label,
            custom=bool(custom),
            status="accepted",
            scope=scope,
            derived_from=list(derived_from),
            geometry_head_op=self.manifest.head_op,
            mask_blob=mask_blob,
            bbox=list(bbox),
            depth_rank=int(depth_rank),
            visible=bool(visible),
            occluded_by=list(occluded_by or []),
            confidence=confidence,
            appearance=appearance,
            stale=bool(stale),
            provenance=provenance,
        )
        self.manifest.regions.append(region)
        op = self._append_history_op(
            op_name, region.id, op_params, actor,
            input_blob=head_blob, output_blob=head_blob,
            affected_blob=mask_blob, stage_blobs={"mask_blob": mask_blob},
        )
        region.geometry_head_op = op.index
        region.provenance.op_id = op.op_id
        self.save()
        return region

    def _require_region(self, region_id) -> Region:
        region = self.get_region(str(region_id)) if region_id is not None else None
        if region is None:
            raise NoTargetError(f"no region with id {region_id!r}")
        return region

    def _require_active_region(self, region_id) -> Region:
        region = self._require_region(region_id)
        if region.status != "accepted":
            raise InvalidRegionError(
                f"region {region.id!r} has status {region.status!r}; "
                "only accepted regions can be edited")
        return region

    def _dispatch_mask_op(self, base_u8, op, params, shape) -> np.ndarray:
        params = dict(params or {})
        try:
            if op == "brush":
                if params.get("points") is None:
                    raise InvalidRegionError("brush requires params['points']")
                if params.get("radius") is None:
                    raise InvalidRegionError("brush requires params['radius']")
                return mask_ops.brush(
                    base_u8, params["points"], params["radius"],
                    erase=bool(params.get("erase", False)))
            if op in ("polygon", "lasso"):
                if params.get("points") is None:
                    raise InvalidRegionError(f"{op} requires params['points']")
                return getattr(mask_ops, op)(base_u8, params["points"])
            if op == "rectangle":
                p1, p2 = params.get("p1"), params.get("p2")
                if (p1 is None or p2 is None) and params.get("points"):
                    pts = list(params["points"])
                    if len(pts) >= 2:
                        p1, p2 = pts[0], pts[1]
                if (p1 is None or p2 is None) and all(
                        k in params for k in ("x", "y", "w", "h")):
                    # x/y/w/h form: w/h are pixel counts.
                    p1 = [params["x"], params["y"]]
                    p2 = [params["x"] + params["w"] - 1,
                          params["y"] + params["h"] - 1]
                if p1 is None or p2 is None:
                    raise InvalidRegionError(
                        "rectangle requires p1/p2 (or x/y/w/h)")
                return mask_ops.rectangle(base_u8, p1, p2)
            if op == "ellipse":
                center, axes = params.get("center"), params.get("axes")
                corners = None
                if params.get("p1") is not None and params.get("p2") is not None:
                    corners = (params["p1"], params["p2"])
                elif params.get("bbox") is not None and len(list(params["bbox"])) == 4:
                    b = list(params["bbox"])
                    corners = ([b[0], b[1]], [b[2], b[3]])
                if (center is None or axes is None) and corners is not None:
                    q1, q2 = _point_xy(corners[0]), _point_xy(corners[1])
                    if q1 is not None and q2 is not None:
                        center = [(q1[0] + q2[0]) / 2.0, (q1[1] + q2[1]) / 2.0]
                        axes = [abs(q2[0] - q1[0]) / 2.0, abs(q2[1] - q1[1]) / 2.0]
                if center is None or axes is None:
                    raise InvalidRegionError(
                        "ellipse requires center/axes (or p1/p2 bbox)")
                return mask_ops.ellipse(base_u8, center, axes)
            if op in ("grow", "contract", "feather"):
                px = params.get("px", params.get("pixels", params.get("amount")))
                if px is None:
                    raise InvalidRegionError(f"{op} requires params['px']")
                return getattr(mask_ops, op)(base_u8, px)
            if op == "invert":
                return mask_ops.invert(base_u8)
            if op in ("union", "intersect", "subtract"):
                other_id = (params.get("other_region_id")
                            or params.get("other_id") or params.get("other"))
                if other_id is None:
                    raise InvalidRegionError(
                        f"{op} requires params['other_region_id']")
                other = self.get_region(str(other_id))
                if other is None:
                    if self.get_proposal(str(other_id)) is not None:
                        raise InvalidRegionError(
                            f"id {other_id!r} is a proposal, not an accepted region")
                    raise NoTargetError(f"no region with id {other_id!r}")
                if other.status == "deleted":
                    raise InvalidRegionError(
                        f"region {other.id!r} has status 'deleted'; "
                        "cannot combine with a deleted region")
                other_u8 = self.region_mask(other, shape).astype(np.uint8) * 255
                return mask_ops.combine(base_u8, other_u8, op)
            if op == "duplicate":
                return np.array(base_u8, copy=True)
            if op == "clear":
                return mask_ops.clear(base_u8)
            raise InvalidRegionError(
                f"unknown mask op {op!r}; expected one of {sorted(self._MASK_OPS)}")
        except mask_ops.MaskOpError as exc:
            raise InvalidRegionError(str(exc)) from exc

    def apply_mask_op(self, region_id: str, op: str, params: dict,
                      actor: str = "user") -> Region:
        """Apply a pure mask op to *region_id*'s mask, minting a new Region.

        The source region stays active (derived edits are siblings).
        Empty/full-canvas results are refused before any write, leaving
        the project untouched.
        """
        with self._locked():
            op_name = str(op).strip().lower()
            if op_name not in self._MASK_OPS:
                raise InvalidRegionError(
                    f"unknown mask op {op!r}; expected one of {sorted(self._MASK_OPS)}")
            source = self._require_active_region(region_id)
            op_params = dict(params or {})
            shape = (self.manifest.source.height, self.manifest.source.width)
            base = self.region_mask(source, shape).astype(np.uint8) * 255
            result = self._dispatch_mask_op(base, op_name, op_params, shape)
            fg = self._validate_mask_result(result, op_name)
            bbox = self._mask_bbox(fg)
            result_u8 = np.asarray(result).astype(np.uint8)
            blob = self.store.put_bytes(encode_png(result_u8))
            label = op_params.get("label", source.label)
            if label is not None:
                label = str(label)
            custom = bool(op_params.get(
                "custom",
                is_custom_label(label)
                if (label and "label" in op_params) else source.custom))
            prov = source.provenance.model_copy(deep=True)
            prov.source = "derived"
            prov.provider_id = "manual"
            prov.accepted_by = actor
            prov.source_head_op = self.manifest.head_op
            prov.source_image_hash = self._head_blob()
            prov.params_hash = hashlib.sha256(
                f"{blob}:{op_name}:"
                f"{_canonical_json(self._mask_params_jsonable(op_params))}"
                .encode()).hexdigest()
            if label is not None:
                prov.prompt = label
            return self._mint_mask_region(
                op_name=op_name, actor=actor, label=label, custom=custom,
                character_id=source.character_id, scope=source.scope,
                derived_from=[source.id], mask_blob=blob, bbox=bbox,
                appearance=self._mask_appearance(result_u8, source.appearance),
                confidence=source.confidence.model_copy(deep=True),
                provenance=prov,
                op_params={**op_params, "source_region_id": source.id},
                visible=source.visible, depth_rank=source.depth_rank,
                occluded_by=list(source.occluded_by), stale=False,
            )

    def create_region(self, label: str, first_op: dict,
                      actor: str = "user") -> Region:
        """Create a Region by applying *first_op* to an empty canvas mask."""
        with self._locked():
            if label is None or not str(label).strip():
                raise InvalidRegionError(
                    "create_region requires a non-empty label")
            region_label = str(label).strip()
            if not isinstance(first_op, dict) or not first_op.get("op"):
                raise InvalidRegionError(
                    "create_region requires first_op={'op': ..., 'params': {...}}")
            op_name = str(first_op["op"]).strip().lower()
            if op_name not in self._MASK_OPS:
                raise InvalidRegionError(
                    f"unknown mask op {first_op['op']!r}; "
                    f"expected one of {sorted(self._MASK_OPS)}")
            op_params = dict(first_op.get("params") or {})
            if op_params.get("label") is not None:
                if not str(op_params["label"]).strip():
                    raise InvalidRegionError(
                        "create_region label override must be non-empty")
                region_label = str(op_params["label"]).strip()
            shape = (self.manifest.source.height, self.manifest.source.width)
            base = np.zeros(shape, dtype=np.uint8)
            result = self._dispatch_mask_op(base, op_name, op_params, shape)
            fg = self._validate_mask_result(result, op_name)
            bbox = self._mask_bbox(fg)
            scope = str(op_params.get("scope")
                        or first_op.get("scope") or "character")
            if scope not in ("character", "scene"):
                raise InvalidRegionError(f"invalid scope {scope!r}")
            if scope == "scene":
                character_id = None
            else:
                char = self._ensure_character(
                    op_params.get("character_id") or first_op.get("character_id"),
                    bbox=bbox)
                character_id = char.id
            custom = bool(op_params.get("custom", is_custom_label(region_label)))
            result_u8 = np.asarray(result).astype(np.uint8)
            blob = self.store.put_bytes(encode_png(result_u8))
            prov = Provenance(
                source="manual",
                provider_id="manual",
                provider_version="1",
                params_hash=hashlib.sha256(
                    f"{blob}:{op_name}:"
                    f"{_canonical_json(self._mask_params_jsonable(op_params))}"
                    .encode()).hexdigest(),
                prompt=region_label,
                source_head_op=self.manifest.head_op,
                source_image_hash=self._head_blob(),
                accepted_by=actor,
            )
            return self._mint_mask_region(
                op_name=op_name, actor=actor, label=region_label,
                custom=custom, character_id=character_id, scope=scope,
                derived_from=[], mask_blob=blob, bbox=bbox,
                appearance=self._mask_appearance(result_u8, None),
                confidence=Confidence(), provenance=prov,
                op_params=op_params, visible=True, depth_rank=0,
                occluded_by=[], stale=False,
            )

    def rename_region(self, region_id, label, actor: str = "user") -> Region:
        """Mint a new Region with *label*, superseding the old record."""
        with self._locked():
            old = self._require_active_region(region_id)
            if label is None or not str(label).strip():
                raise InvalidRegionError(
                    "rename_region requires a non-empty label")
            new_label = str(label).strip()
            new_id = uuid.uuid4().hex
            prov = old.provenance.model_copy(deep=True)
            prov.accepted_by = actor
            prov.source_head_op = self.manifest.head_op
            prov.source_image_hash = self._head_blob()
            prov.prompt = new_label
            prov.params_hash = hashlib.sha256(
                f"{old.mask_blob}:rename:{new_label}:{old.id}".encode()
            ).hexdigest()
            appearance = (
                old.appearance.model_copy(deep=True) if old.appearance else None)
            old.status = "superseded"
            self.manifest.relations.append(
                Relation(type="SUPERSEDES", **{"from": new_id}, to=old.id))
            return self._mint_mask_region(
                op_name="region_rename", actor=actor, label=new_label,
                custom=is_custom_label(new_label),
                character_id=old.character_id, scope=old.scope,
                derived_from=[old.id], mask_blob=old.mask_blob,
                bbox=list(old.bbox), appearance=appearance,
                confidence=old.confidence.model_copy(deep=True),
                provenance=prov,
                op_params={"label": new_label, "source_region_id": old.id},
                visible=old.visible, depth_rank=old.depth_rank,
                occluded_by=list(old.occluded_by), stale=old.stale,
                region_id=new_id,
            )

    def delete_region(self, region_id, actor: str = "user") -> Region:
        """Mark a region deleted (in place); its mask blob stays for GC."""
        with self._locked():
            region = self._require_region(region_id)
            if region.status == "deleted":
                raise InvalidRegionError(
                    f"region {region.id!r} is already deleted")
            region.status = "deleted"
            head_blob = self._head_blob()
            self._append_history_op(
                "region_delete", region.id, {"region_id": region.id}, actor,
                input_blob=head_blob, output_blob=head_blob,
                affected_blob=region.mask_blob,
                stage_blobs={"mask_blob": region.mask_blob})
            self.save()
            return region

    def duplicate_region(self, region_id, actor: str = "user") -> Region:
        return self.apply_mask_op(region_id, "duplicate", {}, actor=actor)

    def set_region_visible(self, region_id, visible: bool,
                           actor: str = "user") -> Region:
        """Toggle visibility in place (as stale/status are mutated elsewhere)."""
        with self._locked():
            region = self._require_region(region_id)
            if region.status == "deleted":
                raise InvalidRegionError(
                    f"region {region.id!r} has status 'deleted'; "
                    "cannot change visibility of a deleted region")
            region.visible = bool(visible)
            head_blob = self._head_blob()
            self._append_history_op(
                "region_set_visible", region.id,
                {"region_id": region.id, "visible": bool(visible)}, actor,
                input_blob=head_blob, output_blob=head_blob,
                affected_blob=region.mask_blob,
                stage_blobs={"mask_blob": region.mask_blob})
            self.save()
            return region

    def revalidate_region(self, region_id, actor: str = "user") -> Region:
        """Clear the stale flag in place (mirrors commit's in-place stale=set)
        and persist, unblocking build_plan/execute_plan for this region."""
        with self._locked():
            region = self._require_region(region_id)
            if region.status == "deleted":
                raise InvalidRegionError(
                    f"region {region.id!r} has status 'deleted'; "
                    "cannot revalidate a deleted region")
            region.stale = False
            head_blob = self._head_blob()
            self._append_history_op(
                "region_revalidate", region.id,
                {"region_id": region.id}, actor,
                input_blob=head_blob, output_blob=head_blob,
                affected_blob=region.mask_blob,
                stage_blobs={"mask_blob": region.mask_blob})
            self.save()
            return region

    def list_regions(self) -> list[Region]:
        """All regions (accepted, superseded and deleted) in project order."""
        return list(self.manifest.regions)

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
                if self.get_proposal(str(region_id)) is not None:
                    raise InvalidRegionError(
                        f"id {region_id!r} is a proposal, not an accepted region")
                raise NoTargetError(f"no region with id {region_id!r}")
            if region.status != "accepted":
                raise InvalidRegionError(
                    f"region {region.id!r} has status {region.status!r}; "
                    "only accepted regions are op targets")
            return region
        if character_id is None and label is None:
            raise NoTargetError("selector needs region_id, or character_id/label")
        matches = []
        for r in self.manifest.regions:
            if r.status != "accepted":
                continue
            if character_id is not None and r.character_id != character_id:
                continue
            if label is not None and (r.label or "").strip().lower() != str(label).strip().lower():
                continue
            matches.append(r)
        if not matches:
            # A label/id that exists only as a proposal is invalid, not absent.
            if label is not None:
                for p in self.manifest.proposals:
                    cand = p.label or p.prompt or ""
                    if cand.strip().lower() == str(label).strip().lower():
                        raise InvalidRegionError(
                            f"label {label!r} exists only as a proposal; "
                            "accept it before using it as a target")
            raise NoTargetError(
                f"no region matches character_id={character_id!r} label={label!r}"
            )
        if len(matches) > 1:
            raise AmbiguousError(
                f"{len(matches)} regions match selector; use --region to disambiguate"
            )
        return matches[0]

    def _validate_warp_on_canvas(self, params: dict) -> None:
        width = self.manifest.source.width
        height = self.manifest.source.height
        for key in ("anchor", "tip", "target_tip"):
            pt = _point_xy(params.get(key))
            if pt is None:
                continue
            x, y = pt
            if not (0 <= x < width and 0 <= y < height):
                raise OffCanvasError(
                    f"warp {key}=({x}, {y}) is outside the canvas "
                    f"({width}x{height}); refusing instead of clamping")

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

        if op_type == "warp":
            self._validate_warp_on_canvas(params)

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
        if region.status != "accepted":
            raise InvalidRegionError(
                f"region {region.id!r} has status {region.status!r}; "
                "only accepted regions are op targets")
        if region.stale:
            raise StalePlanError(f"region {region.id!r} is stale")
        if plan.op_type == "warp":
            self._validate_warp_on_canvas(plan.params)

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
                with _evict_on_provider_error("lama-onnx"):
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
                with _evict_on_provider_error("sd-inpaint"):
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
        # R4: carry the plan's requested-mask count verbatim (no recount).
        metrics["mask_pixels"] = int(plan.mask_pixels)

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

    # --- pending (per-result records under pending/) ---
    @property
    def pending_dir(self) -> Path:
        return self.project_dir / "pending"

    @property
    def pending_path(self) -> Path:
        return self.pending_dir

    def _pending_file(self, result_id: str) -> Path:
        return self.pending_dir / f"{result_id}.json"

    def _migrate_legacy_pending(self) -> None:
        legacy = self.project_dir / "pending.json"
        if not legacy.exists():
            return
        if self.pending_dir.is_dir() and any(self.pending_dir.glob("*.json")):
            return
        try:
            data = json.loads(legacy.read_text())
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict) or not data:
            return
        written: list[Path] = []
        try:
            self.pending_dir.mkdir(parents=True, exist_ok=True)
            for result_id, record in data.items():
                if not isinstance(record, dict):
                    continue
                rec = dict(record)
                rec.setdefault("result_id", str(result_id))
                path = self._pending_file(str(result_id))
                _atomic_write_bytes(
                    path,
                    (json.dumps(rec, indent=2, sort_keys=True) + "\n").encode(),
                )
                written.append(path)
        except OSError:
            return
        if written:
            try:
                legacy.unlink()
            except OSError:
                pass

    def _load_pending_records(self) -> list[dict]:
        self._migrate_legacy_pending()
        out: list[dict] = []
        if self.pending_dir.is_dir():
            for p in sorted(self.pending_dir.glob("*.json")):
                try:
                    data = json.loads(p.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(data, dict):
                    out.append(data)
        return out

    def _load_pending(self) -> dict:
        return {
            str(rec.get("result_id")): rec
            for rec in self._load_pending_records()
            if rec.get("result_id")
        }

    def save_pending(self, result: Result) -> str:
        with self._locked():
            self._migrate_legacy_pending()
            self.pending_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(
                self._pending_file(result.result_id),
                (json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n").encode(),
            )
            return result.result_id

    def load_pending(self, result_id: str) -> Result:
        self._migrate_legacy_pending()
        path = self._pending_file(str(result_id))
        if not path.exists():
            raise NoTargetError(f"no pending result {result_id!r}")
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise NoTargetError(f"no pending result {result_id!r}") from exc
        return Result.from_dict(data)

    def list_pending(self) -> list[dict]:
        return self._load_pending_records()

    def _drop_pending(self, result_id: str) -> None:
        path = self._pending_file(str(result_id))
        try:
            path.unlink()
        except OSError:
            pass
        # keep pending_path.exists() False when empty (compat)
        try:
            if self.pending_dir.exists() and not any(self.pending_dir.iterdir()):
                self.pending_dir.rmdir()
        except OSError:
            pass

    # --- commit / reject ---
    def commit(self, result, confirm_degraded: bool = False, actor: str = "user") -> Any:
        if isinstance(result, dict):
            result = Result.from_dict(result)
        with self._locked():
            if result.head_op != self.manifest.head_op:
                raise StalePlanError(
                    f"result built at head_op={result.head_op}, project at head_op={self.manifest.head_op}"
                )
            degraded = bool(result.degraded or (result.metrics or {}).get("degraded"))
            confirmed = bool(confirm_degraded or getattr(result, "confirm_degraded", False))
            if degraded and not confirmed:
                raise DegradedConfirmRequiredError(
                    "degraded preview requires confirm_degraded=True to commit")
            region_row = self.get_region(result.region_id)
            if region_row is not None and region_row.status != "accepted":
                raise InvalidRegionError(
                    f"region {region_row.id!r} has status {region_row.status!r}")

            head_before = (
                self.manifest.ops[self.manifest.head_op]
                if 0 <= self.manifest.head_op < len(self.manifest.ops) else None
            )
            parent_id = head_before.op_id if head_before else None
            parent_hash = (
                head_before.op_hash if head_before and head_before.op_hash
                else genesis_hash(self.manifest.project_id)
            )
            index = len(self.manifest.ops)
            providers = result.providers_used or [result.actual_provider]
            op = OpRecord(
                index=index,
                type=result.op_type,
                plan_hash=result.plan_hash,
                op_id=uuid.uuid4().hex,
                parent_id=parent_id,
                parent_hash=parent_hash,
                op_hash="",
                catalogue_op=result.op_type,
                region_id=result.region_id,
                input_blob=result.input_blob,
                output_blob=result.preview_blob,
                affected_blob=result.affected_blob,
                uncertainty_blob=result.uncertainty_blob,
                stage_blobs=({"holes": result.uncertainty_blob} if result.uncertainty_blob else {}),
                params=dict(result.params),
                seed=result.seed,
                actor=actor,
                confirm_degraded=confirmed,
                providers_used=list(providers),
                degraded=degraded,
                metrics=result.metrics,
                ts=datetime.now(timezone.utc).isoformat(),
            )
            op.op_hash = op_record_hash(op)
            self.manifest.ops.append(op)
            self.manifest.head_op = index

            if result.op_type == "color":
                region = self.get_region(result.region_id)
                if region is not None:
                    # colour commits never touch stale/geometry flags
                    try:
                        out_img = decode_image(self.store.get_bytes(result.preview_blob))
                        shape = out_img.shape[:2]
                        mask = self.region_mask(region, shape)
                        if mask.any():
                            region.appearance = Appearance(**compute_appearance(out_img, mask))
                    except Exception:
                        pass  # appearance is advisory; commit itself must not fail
            else:
                # non-colour ops invalidate geometry of intersecting regions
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

            try:
                self.save()
            except BaseException:
                try:
                    self.reload()
                except Exception:
                    pass
                raise
            self._drop_pending(result.result_id)
            return op

    def reject(self, result) -> None:
        """Discard one pending preview; delete only its now-unreferenced blobs."""
        if isinstance(result, (str,)):
            result = self.load_pending(result)
        elif isinstance(result, dict):
            result = Result.from_dict(result)
        with self._locked():
            self._drop_pending(result.result_id)
            referenced: set[str] = {self.manifest.source.blob}
            if self.manifest.source.clean_plate_blob:
                referenced.add(self.manifest.source.clean_plate_blob)
            for r in self.manifest.regions:
                referenced.add(r.mask_blob)
            for p in self.manifest.proposals:
                referenced.add(p.mask_blob)
            for op in self.manifest.ops:
                for b in (op.input_blob, op.output_blob, op.affected_blob, op.uncertainty_blob):
                    if b:
                        referenced.add(b)
                for b in (op.stage_blobs or {}).values():
                    if b:
                        referenced.add(str(b))
            for rec in self._load_pending_records():
                for key in ("preview_blob", "candidate_blob", "affected_blob", "uncertainty_blob"):
                    v = rec.get(key)
                    if v:
                        referenced.add(str(v))
            for b in (result.preview_blob, result.candidate_blob,
                      result.affected_blob, result.uncertainty_blob):
                if b and b not in referenced:
                    self.store.delete(b)
            # persist registry cleanup if referenced set changed is unnecessary:
            # blobs table is rewritten on next save; files are GC's concern too.

    discard = reject

    # --- history (parent-linked head pointer) ---
    def _head_record(self) -> OpRecord | None:
        if 0 <= self.manifest.head_op < len(self.manifest.ops):
            return self.manifest.ops[self.manifest.head_op]
        return None

    def _index_of_op(self, op_id: str | None) -> int:
        if op_id is None:
            return -1
        for op in self.manifest.ops:
            if op.op_id == op_id:
                return op.index
        return -1

    def undo(self) -> int:
        with self._locked():
            head = self._head_record()
            if head is not None:
                self.manifest.head_op = self._index_of_op(head.parent_id)
                self.save()
            return self.manifest.head_op

    def redo(self, op_id=None) -> int:
        with self._locked():
            if op_id is not None:
                if isinstance(op_id, int) and not isinstance(op_id, bool):
                    target = op_id if 0 <= op_id < len(self.manifest.ops) else None
                else:
                    target = self._index_of_op(str(op_id))
                    if target < 0:
                        return self.manifest.head_op
                if target != self.manifest.head_op:
                    self.manifest.head_op = int(target)
                    self.save()
                return self.manifest.head_op
            head = self._head_record()
            head_id = head.op_id if head else None
            children = [op for op in self.manifest.ops if op.parent_id == head_id]
            # genesis children have parent_id None; head_id None matches them
            if children:
                target = max(children, key=lambda o: o.index)
                self.manifest.head_op = target.index
                self.save()
            return self.manifest.head_op

    def history(self) -> list[dict]:
        chain: list[OpRecord] = []
        by_id = {op.op_id: op for op in self.manifest.ops if op.op_id}
        cur = self._head_record()
        seen: set[str] = set()
        while cur is not None:
            chain.append(cur)
            if cur.op_id in seen:
                break
            if cur.op_id:
                seen.add(cur.op_id)
            cur = by_id.get(cur.parent_id) if cur.parent_id else None
        chain.reverse()
        return [op.model_dump(by_alias=True, mode="json") for op in chain]


def create_project(project_dir, image_path, kind="photo", rights_note="") -> Engine:
    return Engine.create(project_dir, image_path, kind=kind, rights_note=rights_note)


init_project_engine = create_project
