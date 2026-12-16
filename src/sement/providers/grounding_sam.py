from __future__ import annotations

import gc
import hashlib
import inspect
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..schema import Confidence, Provenance
from .base import ProviderInfo

PROVIDER_ID = "grounding-sam"
GDINO_ENV_VAR = "SEMENT_GDINO_MODEL"
SAM2_ENV_VAR = "SEMENT_SAM2_MODEL"
MODELS_DIR_ENV_VAR = "SEMENT_MODELS_DIR"
GDINO_MODELS_SUBDIR = "grounding-dino-tiny"
SAM2_MODELS_SUBDIR = "sam2.1-hiera-small"
GDINO_REPO = "IDEA-Research/grounding-dino-tiny"
SAM2_REPO = "facebook/sam2.1-hiera-small"
# E1 spike (RTX 3050): GDINO peak ~1055MB, SAM2 loaded only after GDINO release.
VRAM_ESTIMATE_MB = 1100
DEFAULT_THRESHOLD = 0.25


@dataclass
class SegmentDraft:
    """One segmented region, mirroring ManualMask (manual.py) plus confidence."""

    label: str
    mask: np.ndarray  # uint8 0/255
    mask_bytes: bytes
    bbox: list[int]  # [x0, y0, x1, y1] exclusive max, like ManualProvider
    confidence: Confidence = field(default_factory=Confidence)
    character_id: str | None = None
    region_id: str | None = None
    provenance: Provenance | None = None


RegionDraft = SegmentDraft


def _resolve(explicit, env_var, models_subdir=None):
    if explicit:
        return Path(explicit).expanduser(), "argument"
    env = os.environ.get(env_var)
    if env:
        return Path(env).expanduser(), f"env {env_var}"
    if models_subdir:
        models_dir = os.environ.get(MODELS_DIR_ENV_VAR)
        if models_dir:
            cand = Path(models_dir).expanduser() / models_subdir
            if (cand / "config.json").is_file():
                return cand, f"env {MODELS_DIR_ENV_VAR}"
        local = Path.cwd() / "models" / models_subdir
        if (local / "config.json").is_file():
            return local, f"models/{models_subdir}"
    return None, f"env {env_var}"


def resolve_gdino_dir(model_dir=None) -> Path | None:
    return _resolve(model_dir, GDINO_ENV_VAR, GDINO_MODELS_SUBDIR)[0]


def resolve_sam2_dir(model_dir=None) -> Path | None:
    return _resolve(model_dir, SAM2_ENV_VAR, SAM2_MODELS_SUBDIR)[0]


def _missing_reason(detail: str) -> str:
    return (
        f"GroundingDINO+SAM2 weights not found ({detail}); set {GDINO_ENV_VAR} to a "
        f"local snapshot of {GDINO_REPO} and {SAM2_ENV_VAR} to a local snapshot of "
        f"{SAM2_REPO}, each containing config.json, or set {MODELS_DIR_ENV_VAR} to a "
        f"models directory holding {GDINO_MODELS_SUBDIR}/ and {SAM2_MODELS_SUBDIR}/ "
        "(or place them under models/ in the working directory; "
        "runtime never downloads weights)"
    )


def grounding_sam_provider_info(gdino_dir=None, sam2_dir=None) -> ProviderInfo:
    """Truthful availability without loading weights or downloading.

    Weights-first (like sd/lama): either env unset, dir missing, or config.json
    absent -> missing_weights. Then torch/transformers importability ->
    unavailable. CUDA is preferred (fp16); CPU fp32 stays available (slow).
    """
    import importlib.util

    gdino_path, gdino_src = _resolve(gdino_dir, GDINO_ENV_VAR, GDINO_MODELS_SUBDIR)
    sam_path, sam_src = _resolve(sam2_dir, SAM2_ENV_VAR, SAM2_MODELS_SUBDIR)
    problems = []
    if gdino_path is None:
        problems.append(
            f"{GDINO_ENV_VAR} unset and no config.json under "
            f"{MODELS_DIR_ENV_VAR}/{GDINO_MODELS_SUBDIR} or models/{GDINO_MODELS_SUBDIR}"
        )
    elif not (gdino_path / "config.json").is_file():
        problems.append(f"no config.json under {gdino_path} (from {gdino_src})")
    if sam_path is None:
        problems.append(
            f"{SAM2_ENV_VAR} unset and no config.json under "
            f"{MODELS_DIR_ENV_VAR}/{SAM2_MODELS_SUBDIR} or models/{SAM2_MODELS_SUBDIR}"
        )
    elif not (sam_path / "config.json").is_file():
        problems.append(f"no config.json under {sam_path} (from {sam_src})")
    if problems:
        return ProviderInfo(
            id=PROVIDER_ID, kind="segment", version="1",
            licence_spdx="Apache-2.0", vram_estimate_mb=VRAM_ESTIMATE_MB,
            status="missing_weights", reason=_missing_reason("; ".join(problems)),
        )
    # transformers 5.x Sam2ImageProcessor hard-requires torchvision.
    missing = [m for m in ("torch", "transformers", "torchvision")
               if importlib.util.find_spec(m) is None]
    if missing:
        return ProviderInfo(
            id=PROVIDER_ID, kind="segment", version="1",
            licence_spdx="Apache-2.0", vram_estimate_mb=VRAM_ESTIMATE_MB,
            status="unavailable",
            reason=(
                f"{', '.join(missing)} not installed; install the generative extra "
                "(uv sync --extra generative) to use grounding-sam "
                "(the transformers Sam2Processor also requires torchvision)"
            ),
        )
    return ProviderInfo(
        id=PROVIDER_ID, kind="segment", version="1", licence_spdx="Apache-2.0",
        vram_estimate_mb=VRAM_ESTIMATE_MB, status="available", reason=None,
    )


provider_info = grounding_sam_provider_info


def _bbox_of(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask > 0)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _clip_box(box, w: int, h: int) -> list[float]:
    return [
        max(0.0, min(float(box[0]), float(w))),
        max(0.0, min(float(box[1]), float(h))),
        max(0.0, min(float(box[2]), float(w))),
        max(0.0, min(float(box[3]), float(h))),
    ]


def _to_list(value) -> list:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value)


def _flat_floats(value) -> list[float]:
    out: list[float] = []

    def walk(v):
        if isinstance(v, (list, tuple)):
            for item in v:
                walk(item)
        elif v is not None:
            out.append(float(v))

    walk(_to_list(value) if not isinstance(value, (list, tuple)) else value)
    return out


def _cpu(value):
    if hasattr(value, "cpu"):
        try:
            return value.cpu()
        except Exception:
            return value
    return value


def _release(obj) -> None:
    if obj is None:
        return
    for name in ("close", "release", "unload"):
        fn = getattr(obj, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
            return


def _empty_cache(torch_mod) -> None:
    if torch_mod is None:
        return
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


def _call_factory(factory, model_dir, dtype, device):
    try:
        arity = len(inspect.signature(factory).parameters)
    except (TypeError, ValueError):
        arity = 3
    if arity >= 3:
        bundle = factory(model_dir, dtype, device)
    elif arity == 2:
        bundle = factory(model_dir, dtype)
    elif arity == 1:
        bundle = factory(model_dir)
    else:
        bundle = factory()
    if isinstance(bundle, (tuple, list)) and len(bundle) == 2:
        return bundle[0], bundle[1]
    return (
        getattr(bundle, "processor", None) or getattr(bundle, "proc", None),
        getattr(bundle, "model", None),
    )


def _move_inputs(inputs, torch_mod, device, dtype):
    if torch_mod is None:
        return inputs
    try:
        items = inputs.items()
    except AttributeError:
        return inputs
    out = {}
    for k, v in items:
        if isinstance(v, torch_mod.Tensor):
            out[k] = v.to(device, dtype) if dtype is not None and v.is_floating_point() else v.to(device)
        else:
            out[k] = v
    return out


def _no_grad(torch_mod):
    import contextlib

    if torch_mod is None:
        return contextlib.nullcontext()
    try:
        return torch_mod.no_grad()
    except Exception:
        return contextlib.nullcontext()


def _as_uint8_bgr(image) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return arr


class GroundingSamProvider:
    """Grounding DINO (text -> top box) then SAM2.1 (box -> mask), locally only.

    GDINO runs for all prompts, is released, then SAM2 runs per kept box.
    gdino_factory/sam_factory injection exists for tests (no weights needed);
    a factory takes (model_dir, dtype, device) and returns (processor, model).
    """

    def __init__(self, gdino_model=None, sam2_model=None, gdino_dir=None,
                 sam2_dir=None, gdino_factory=None, sam_factory=None):
        self._gdino_model = gdino_model if gdino_model is not None else gdino_dir
        self._sam2_model = sam2_model if sam2_model is not None else sam2_dir
        self._gdino_factory = gdino_factory
        self._sam_factory = sam_factory
        # SAM stays resident across segment() calls (ADR-0009); GDINO is
        # loaded+released within each call (sequential-unload design).
        self._sam_cache: tuple | None = None
        self._gdino_cache: tuple | None = None
        if gdino_factory is not None or sam_factory is not None:
            self.info = ProviderInfo(
                id=PROVIDER_ID, kind="segment", version="1",
                licence_spdx="Apache-2.0", vram_estimate_mb=VRAM_ESTIMATE_MB,
                status="available", reason=None,
            )
        else:
            self.info = grounding_sam_provider_info(self._gdino_model, self._sam2_model)

    def _load_gdino(self, dtype, device):
        if self._gdino_factory is not None:
            path, _ = _resolve(self._gdino_model, GDINO_ENV_VAR, GDINO_MODELS_SUBDIR)
            return _call_factory(self._gdino_factory, path, dtype, device)
        path, source = _resolve(self._gdino_model, GDINO_ENV_VAR, GDINO_MODELS_SUBDIR)
        if path is None or not (path / "config.json").is_file():
            raise FileNotFoundError(_missing_reason(
                f"no config.json under {path} (from {source})" if path else f"{GDINO_ENV_VAR} unset"))
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except Exception as exc:
            raise RuntimeError(f"grounding-sam: torch/transformers unavailable ({exc})") from exc
        try:
            proc = AutoProcessor.from_pretrained(str(path), local_files_only=True)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                str(path), dtype=dtype, local_files_only=True).to(device).eval()
        except Exception as exc:
            raise RuntimeError(f"grounding-sam: GDINO load failed: {exc}") from exc
        return proc, model

    def _load_sam(self, dtype, device):
        if self._sam_factory is not None:
            path, _ = _resolve(self._sam2_model, SAM2_ENV_VAR, SAM2_MODELS_SUBDIR)
            return _call_factory(self._sam_factory, path, dtype, device)
        path, source = _resolve(self._sam2_model, SAM2_ENV_VAR, SAM2_MODELS_SUBDIR)
        if path is None or not (path / "config.json").is_file():
            raise FileNotFoundError(_missing_reason(
                f"no config.json under {path} (from {source})" if path else f"{SAM2_ENV_VAR} unset"))
        try:
            import torch  # noqa: F401
            from transformers import Sam2Model, Sam2Processor
        except Exception as exc:
            raise RuntimeError(f"grounding-sam: torch/transformers unavailable ({exc})") from exc
        try:
            proc = Sam2Processor.from_pretrained(str(path), local_files_only=True)
            model = Sam2Model.from_pretrained(
                str(path), dtype=dtype, local_files_only=True).to(device).eval()
        except Exception as exc:
            raise RuntimeError(
                f"grounding-sam: SAM2 load failed: {exc} "
                "(the transformers Sam2Processor requires torchvision; "
                "install it alongside the generative extra)") from exc
        return proc, model

    def _get_sam(self, dtype, device):
        if self._sam_cache is None:
            self._sam_cache = self._load_sam(dtype, device)
        return self._sam_cache

    def unload(self) -> None:
        """Release resident SAM (+ GDINO if held); next call reloads."""
        for cache in (self._gdino_cache, self._sam_cache):
            if cache:
                proc, model = cache
                _release(model)
                _release(proc)
        self._gdino_cache = None
        self._sam_cache = None
        gc.collect()
        try:
            import torch

            _empty_cache(torch)
        except Exception:
            pass

    close = unload
    reset = unload

    def segment(self, image, prompt=None, prompts=None, labels=None,
                threshold=DEFAULT_THRESHOLD, character_id=None,
                start_index=1, **kwargs):
        if prompts is None:
            prompts = kwargs.pop("prompts", None)
        if labels is None:
            labels = kwargs.pop("labels", None)
        if "threshold" in kwargs:
            threshold = kwargs.pop("threshold")
        raw = prompts if prompts is not None else labels
        if raw is None:
            raw = prompt
        if raw is None:
            raw = kwargs.pop("prompt", None)
        if raw is None:
            return []
        if isinstance(raw, str):
            raw = [p.strip() for p in raw.split(",")] if "," in raw else [raw]
        label_list = [str(x).strip() for x in raw if str(x).strip()]
        if not label_list:
            return []
        threshold = float(threshold)

        try:
            import torch as torch_mod
        except Exception:
            torch_mod = None
        if torch_mod is not None:
            try:
                device = "cuda" if torch_mod.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
            dtype = torch_mod.float16 if device == "cuda" else torch_mod.float32
        else:
            device, dtype = "cpu", None

        img_bgr = _as_uint8_bgr(image)
        h, w = img_bgr.shape[:2]
        from PIL import Image as PILImage

        pil_image = PILImage.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

        # Stage 1: GDINO for every prompt, then release before SAM loads.
        detections = []  # (label, sent_text, score, clipped_box)
        gdino_proc = gdino_model = None
        try:
            gdino_proc, gdino_model = self._load_gdino(dtype, device)
            self._gdino_cache = (gdino_proc, gdino_model)
            for label in label_list:
                clean = label.rstrip(".")
                sent = clean + "."  # E1: trailing period is critical ("person." 0.925 vs "person" 0.044)
                inputs = gdino_proc(text=sent, images=pil_image, return_tensors="pt")
                inputs = _move_inputs(inputs, torch_mod, device, dtype)
                with _no_grad(torch_mod):
                    out = gdino_model(**inputs)
                res = gdino_proc.post_process_grounded_object_detection(
                    out, threshold=threshold, text_threshold=threshold,
                    target_sizes=[(h, w)],
                )[0]
                boxes = _to_list(res.get("boxes") if isinstance(res, dict) else getattr(res, "boxes", None))
                scores = _flat_floats(res.get("scores") if isinstance(res, dict) else getattr(res, "scores", None))
                if not boxes or not scores:
                    continue
                i = int(max(range(min(len(boxes), len(scores))), key=lambda j: scores[j]))
                score = scores[i]
                if score < threshold:
                    continue
                box = _clip_box(_flat_floats(boxes[i])[:4], w, h)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                detections.append((clean, sent, score, box))
        finally:
            _release(gdino_model)
            _release(gdino_proc)
            self._gdino_cache = None
            del gdino_model, gdino_proc
            gc.collect()
            _empty_cache(torch_mod)

        if not detections:
            return []

        # Stage 2: SAM2 per kept box.
        drafts: list[SegmentDraft] = []
        sam_proc = sam_model = None
        # Stage 2: SAM2 per kept box (resident on instance until unload()).
        sam_proc, sam_model = self._get_sam(dtype, device)  # cached across calls; unload() releases
        for idx, (label, sent, score, box) in enumerate(detections):
            inputs = sam_proc(images=pil_image, input_boxes=[[list(box)]], return_tensors="pt")
            inputs = _move_inputs(inputs, torch_mod, device, dtype)
            with _no_grad(torch_mod):
                out = sam_model(**inputs, multimask_output=False)
            pred_masks = getattr(out, "pred_masks", None)
            if pred_masks is None and isinstance(out, dict):
                pred_masks = out.get("pred_masks")
            processed = sam_proc.post_process_masks(
                _cpu(pred_masks), original_sizes=[(h, w)])[0]
            arr = np.asarray(_cpu(processed) if not hasattr(processed, "detach") else processed.detach().cpu())
            if arr.ndim == 4:
                arr = arr[0, 0]
            elif arr.ndim == 3:
                arr = arr[0]
            mask_bool = arr.astype(bool) if arr.dtype == bool else arr > 0
            if mask_bool.shape != (h, w):
                mask_bool = cv2.resize(
                    mask_bool.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if not mask_bool.any():
                continue
            mask_u8 = (mask_bool.astype(np.uint8)) * 255
            iou = None
            raw_iou = getattr(out, "iou_scores", None)
            if raw_iou is None and isinstance(out, dict):
                raw_iou = out.get("iou_scores", out.get("predicted_iou"))
            iou_flat = _flat_floats(raw_iou)
            if iou_flat:
                # SAM predicted IoU measures box-mask fit, not correctness (E1).
                iou = iou_flat[0]
            ok, enc = cv2.imencode(".png", mask_u8)
            if not ok:
                continue
            mask_bytes = enc.tobytes()
            params_hash = hashlib.sha256(
                mask_bytes + label.encode() + sent.encode()
                + str(box).encode() + str(score).encode()
            ).hexdigest()
            drafts.append(SegmentDraft(
                label=label,
                mask=mask_u8,
                mask_bytes=mask_bytes,
                bbox=_bbox_of(mask_u8),
                confidence=Confidence(detection=score, label=None, mask_iou_pred=iou),
                character_id=character_id,
                region_id=f"region-{start_index + len(drafts)}",
                provenance=Provenance(
                    source="model", provider_id=PROVIDER_ID,
                    provider_version="1", params_hash=params_hash, op_id=None,
                ),
            ))
        return drafts

    __call__ = segment


# friendly alias
GroundingDinoSamProvider = GroundingSamProvider
