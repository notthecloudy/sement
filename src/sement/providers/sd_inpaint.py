from __future__ import annotations

import hashlib
import inspect
import os
import time
from pathlib import Path

import cv2
import numpy as np

from ..composite import to_bool_mask
from .base import ProviderInfo

PROVIDER_ID = "sd-inpaint"
MODEL_ENV_VAR = "SEMENT_SD_INPAINT_MODEL"
SOURCE_REPO = "stable-diffusion-v1-5/stable-diffusion-inpainting"
# E2 spike (RTX 3050 6GB, sequential_cpu_offload): ~1.26 GiB peak VRAM at inference.
VRAM_ESTIMATE_MB = 1300


def _resolve(explicit=None):
    """Return (path_or_None, source). Never downloads, never loads weights."""
    if explicit:
        return Path(explicit).expanduser(), "argument"
    env = os.environ.get(MODEL_ENV_VAR)
    if env:
        return Path(env).expanduser(), f"env {MODEL_ENV_VAR}"
    return None, f"env {MODEL_ENV_VAR}"


def resolve_model_dir(model_dir=None) -> Path | None:
    path, _ = _resolve(model_dir)
    return path


def _is_diffusers_dir(path: Path | None) -> bool:
    return path is not None and path.is_dir() and (path / "model_index.json").is_file()


def _missing_reason(detail: str) -> str:
    return (
        f"SD inpainting weights not found ({detail}); set {MODEL_ENV_VAR} to a local "
        f"diffusers directory containing model_index.json, e.g. a user download of "
        f"{SOURCE_REPO} (runtime never downloads weights)"
    )


def sd_provider_info(model_dir=None) -> ProviderInfo:
    """Truthful availability without loading weights or downloading.

    Order: weights/env first (so missing weights report missing_weights even
    when the optional extra is absent), then importability, then CUDA.
    """
    import importlib.util

    path, source = _resolve(model_dir)
    if path is None:
        return ProviderInfo(
            id=PROVIDER_ID, kind="inpaint", version="1",
            licence_spdx="CreativeML-OpenRAIL-M", vram_estimate_mb=VRAM_ESTIMATE_MB,
            status="missing_weights", reason=_missing_reason("no model directory configured"),
        )
    if not _is_diffusers_dir(path):
        return ProviderInfo(
            id=PROVIDER_ID, kind="inpaint", version="1",
            licence_spdx="CreativeML-OpenRAIL-M", vram_estimate_mb=VRAM_ESTIMATE_MB,
            status="missing_weights",
            reason=_missing_reason(f"no model_index.json under {path} (from {source})"),
        )
    missing = [m for m in ("torch", "diffusers") if importlib.util.find_spec(m) is None]
    if missing:
        return ProviderInfo(
            id=PROVIDER_ID, kind="inpaint", version="1",
            licence_spdx="CreativeML-OpenRAIL-M", vram_estimate_mb=VRAM_ESTIMATE_MB,
            status="unavailable",
            reason=(
                f"{', '.join(missing)} not installed; install the generative extra "
                "(uv sync --extra generative) to use sd-inpaint"
            ),
        )
    try:
        import torch

        if not torch.cuda.is_available():
            return ProviderInfo(
                id=PROVIDER_ID, kind="inpaint", version="1",
                licence_spdx="CreativeML-OpenRAIL-M", vram_estimate_mb=VRAM_ESTIMATE_MB,
                status="unavailable",
                reason="CUDA unavailable: sd-inpaint requires a CUDA GPU "
                       "(torch.cuda.is_available() is False); CPU-only execution is not supported",
            )
    except Exception as exc:  # import/CUDA probe must never crash the registry
        return ProviderInfo(
            id=PROVIDER_ID, kind="inpaint", version="1",
            licence_spdx="CreativeML-OpenRAIL-M", vram_estimate_mb=VRAM_ESTIMATE_MB,
            status="unavailable", reason=f"CUDA check failed for sd-inpaint: {exc}",
        )
    return ProviderInfo(
        id=PROVIDER_ID, kind="inpaint", version="1",
        licence_spdx="CreativeML-OpenRAIL-M", vram_estimate_mb=VRAM_ESTIMATE_MB,
        status="available", reason=None,
    )


provider_info = sd_provider_info


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_uint8_bgr(image) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return arr


def _crop_box(mask: np.ndarray, pad_frac: float = 0.25) -> tuple[int, int, int, int]:
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_x = int(round((x1 - x0) * pad_frac))
    pad_y = int(round((y1 - y0) * pad_frac))
    return (
        max(0, x0 - pad_x), max(0, y0 - pad_y),
        min(w, x1 + pad_x), min(h, y1 + pad_y),
    )


def _model_input_size(cw: int, ch: int) -> tuple[int, int]:
    """Long side clamped to [256, 512]; both dims rounded to a multiple of 8."""
    long_side = max(cw, ch)
    if long_side <= 0:
        return 0, 0
    if long_side < 256:
        scale = 256.0 / long_side
    elif long_side > 512:
        scale = 512.0 / long_side
    else:
        scale = 1.0
    w = max(8, int(round(cw * scale / 8.0)) * 8)
    h = max(8, int(round(ch * scale / 8.0)) * 8)
    return w, h


def _is_pixel_art(params: dict) -> bool:
    return bool(
        params.get("kind") == "pixel_art"
        or params.get("image_kind") == "pixel_art"
        or params.get("source_kind") == "pixel_art"
        or params.get("pixel_art")
    )


class _StubGenerator:
    """Seed record for injected pipelines when torch is absent (tests only)."""

    def __init__(self, device="cuda", seed=None):
        self.device = device
        self.seed = seed

    def manual_seed(self, seed):
        self.seed = int(seed)
        return self


def _call_factory(factory, model_dir):
    try:
        arity = len(inspect.signature(factory).parameters)
    except (TypeError, ValueError):
        arity = 1
    return factory() if arity == 0 else factory(model_dir)


def _configure_pipeline(pipe) -> None:
    """E2-proven setup for a 6GB card; each step skipped if the object lacks it."""
    if hasattr(pipe, "safety_checker"):
        # Upstream NSFW checker false-positives on cropped anime faces and
        # returns black frames (observed in smoke); disable for local use.
        pipe.safety_checker = None
    slicing = getattr(pipe, "enable_attention_slicing", None)
    if callable(slicing):
        slicing()
    to = getattr(pipe, "to", None)
    if callable(to):
        to("cuda")
    offload = getattr(pipe, "enable_sequential_cpu_offload", None)
    if callable(offload):
        offload()


def _output_rgb(result) -> np.ndarray:
    """Pipeline result (PIL .images[0], array, or dict) -> RGB uint8 HWC."""
    item = result
    if hasattr(result, "images"):
        item = result.images[0]
    elif isinstance(result, dict):
        for key in ("images", "output", "image", "result"):
            if key in result:
                item = result[key]
                break
        else:
            item = next(iter(result.values()))
        if isinstance(item, (list, tuple)):
            item = item[0]
    from PIL import Image as PILImage

    if isinstance(item, PILImage.Image):
        return np.asarray(item.convert("RGB")).astype(np.uint8)
    arr = np.asarray(item)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
        arr = arr.transpose(1, 2, 0)
    return arr[:, :, :3]


class SdInpaintProvider:
    """Generative fill via a local SD1.5-inpaint diffusers dir. Never downloads.

    pipeline/pipeline_factory/generator_factory injection exists for tests
    (no weights needed), mirroring LamaOnnxProvider's session injection;
    otherwise a fresh pipeline is loaded per inpaint call and released after.
    """

    def __init__(self, model_dir=None, pipeline=None, pipeline_factory=None,
                 generator_factory=None, model_path=None, session=None,
                 session_factory=None):
        self._model_dir = model_dir if model_dir is not None else model_path
        self._pipeline = pipeline if pipeline is not None else session
        self._pipeline_factory = pipeline_factory or session_factory
        self._generator_factory = generator_factory
        self._sha256_cache: str | None = None
        self._sha256_done = False
        if pipeline is not None or pipeline_factory is not None or session is not None \
                or session_factory is not None:
            self.info = ProviderInfo(
                id=PROVIDER_ID, kind="inpaint", version="1",
                licence_spdx="CreativeML-OpenRAIL-M", vram_estimate_mb=VRAM_ESTIMATE_MB,
                status="available", reason=None,
            )
        else:
            self.info = sd_provider_info(self._model_dir)

    def _model_index_sha256(self) -> str | None:
        if self._sha256_done:
            return self._sha256_cache
        self._sha256_done = True
        path, _ = _resolve(self._model_dir)
        index = path / "model_index.json" if path is not None else None
        if index is not None and index.is_file():
            try:
                self._sha256_cache = _sha256_file(index)
            except OSError:
                self._sha256_cache = None
        return self._sha256_cache

    def _model_dir_name(self) -> str | None:
        path, _ = _resolve(self._model_dir)
        return path.name if path is not None else None

    def _make_generator(self, seed: int):
        if self._generator_factory is not None:
            return self._generator_factory(seed)
        try:
            import torch

            return torch.Generator(device="cuda").manual_seed(seed)
        except Exception:
            return _StubGenerator("cuda", seed)

    def _load_pipeline(self):
        """Return (pipe, created, load_ms_or_None)."""
        if self._pipeline is not None:
            return self._pipeline, False, None
        path, source = _resolve(self._model_dir)
        if self._pipeline_factory is not None:
            if path is not None and not _is_diffusers_dir(path) and self._model_dir is None \
                    and os.environ.get(MODEL_ENV_VAR) is None:
                arg = None  # factory-only tests may run without any model dir
            else:
                arg = path
            t0 = time.perf_counter()
            pipe = _call_factory(self._pipeline_factory, arg)
            _configure_pipeline(pipe)
            return pipe, True, float((time.perf_counter() - t0) * 1000.0)
        if not _is_diffusers_dir(path):
            raise FileNotFoundError(_missing_reason(
                f"no model_index.json under {path} (from {source})" if path
                else "no model directory configured"))
        try:
            import torch
            from diffusers import StableDiffusionInpaintPipeline
        except Exception as exc:
            raise RuntimeError(
                f"sd-inpaint: torch/diffusers unavailable ({exc}); "
                "install the generative extra (uv sync --extra generative)"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                "sd-inpaint: CUDA unavailable (torch.cuda.is_available() is False); "
                "CPU-only execution is not supported"
            )
        t0 = time.perf_counter()
        try:
            try:
                pipe = StableDiffusionInpaintPipeline.from_pretrained(
                    str(path), torch_dtype=torch.float16, local_files_only=True,
                )
            except Exception:
                # fp16-only snapshots (as downloaded by the E2 spike) carry no
                # default-variant weights; fall back to the E2-proven variant.
                pipe = StableDiffusionInpaintPipeline.from_pretrained(
                    str(path), torch_dtype=torch.float16, local_files_only=True,
                    variant="fp16", use_safetensors=True,
                )
            _configure_pipeline(pipe)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"sd-inpaint: pipeline load failed: {exc}") from exc
        return pipe, True, float((time.perf_counter() - t0) * 1000.0)

    def inpaint(self, image, mask, params=None, **kwargs):
        merged: dict = {}
        if isinstance(params, dict):
            merged.update(params)
        merged.update(kwargs)

        prompt = merged.get("prompt")
        if prompt is None or not str(prompt).strip():
            raise ValueError("sd-inpaint requires a non-empty 'prompt' param")
        if _is_pixel_art(merged):
            raise ValueError(
                "sd-inpaint refuses pixel_art sources: generative inpainting would "
                "destroy pixel_art fidelity; use a classical fill instead"
            )

        negative_prompt = str(merged.get("negative_prompt") or "")
        seed_raw = merged.get("seed", 42)
        seed = 42 if seed_raw is None else int(seed_raw)
        steps_raw = merged.get("steps", merged.get("num_inference_steps", 20))
        steps = 20 if steps_raw is None else int(steps_raw)
        guidance_raw = merged.get("guidance", merged.get("guidance_scale", 7.5))
        guidance = 7.5 if guidance_raw is None else float(guidance_raw)

        img = _as_uint8_bgr(image)
        m = to_bool_mask(mask, img.shape[:2])
        metrics: dict = {
            "provider": PROVIDER_ID,
            "provider_id": PROVIDER_ID,
            "degraded": False,
            "masked_pixels": int(m.sum()),
            "model_dir_name": self._model_dir_name(),
            "model_index_sha256": self._model_index_sha256(),
            "seed": seed,
            "steps": steps,
            "guidance": guidance,
            "crop_box": None,
            "model_input_size": [0, 0],
            "inference_ms": 0.0,
        }
        if not m.any():
            return img.copy(), None, metrics

        x0, y0, x1, y1 = _crop_box(m)
        metrics["crop_box"] = [x0, y0, x1, y1]
        cw, ch = x1 - x0, y1 - y0
        mw, mh = _model_input_size(cw, ch)
        metrics["model_input_size"] = [mw, mh]

        from PIL import Image as PILImage

        crop_bgr = img[y0:y1, x0:x1]
        crop_mask = m[y0:y1, x0:x1]
        pil_image = PILImage.fromarray(
            cv2.cvtColor(cv2.resize(crop_bgr, (mw, mh), interpolation=cv2.INTER_LINEAR),
                         cv2.COLOR_BGR2RGB))
        pil_mask = PILImage.fromarray(
            (cv2.resize(crop_mask.astype(np.uint8), (mw, mh),
                        interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8))

        pipe = None
        created = False
        try:
            try:
                pipe, created, load_ms = self._load_pipeline()
            except (FileNotFoundError, RuntimeError):
                raise
            except Exception as exc:
                raise RuntimeError(f"sd-inpaint: pipeline load failed: {exc}") from exc
            if load_ms is not None:
                metrics["load_ms"] = float(load_ms)

            generator = self._make_generator(seed)
            t0 = time.perf_counter()
            try:
                result = pipe(
                    prompt=str(prompt),
                    negative_prompt=negative_prompt,
                    image=pil_image,
                    mask_image=pil_mask,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=generator,
                )
            except RuntimeError as exc:
                raise RuntimeError(f"sd-inpaint inference failed: {exc}") from exc
            except Exception as exc:
                raise RuntimeError(f"sd-inpaint inference failed: {exc}") from exc
            metrics["inference_ms"] = float((time.perf_counter() - t0) * 1000.0)

            out_rgb = _output_rgb(result)
            back_bgr = cv2.resize(
                cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), (cw, ch),
                interpolation=cv2.INTER_LINEAR)
            candidate = img.copy()
            candidate[y0:y1, x0:x1] = back_bgr  # whole crop; engine composites mask area
            return candidate, None, metrics
        finally:
            if created and pipe is not None:
                del pipe
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    __call__ = inpaint


# friendly aliases
SDInpaintProvider = SdInpaintProvider
StableDiffusionInpaintProvider = SdInpaintProvider
