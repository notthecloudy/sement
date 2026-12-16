from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import cv2
import numpy as np

from ..composite import to_bool_mask
from .base import ProviderInfo

PROVIDER_ID = "lama-onnx"
MODEL_ENV_VAR = "SEMENT_LAMA_MODEL"
MODELS_DIR_ENV_VAR = "SEMENT_MODELS_DIR"
LOCAL_MODEL_REL = Path("models") / "lama.onnx"
# Verified against opencv/inpainting_lama (inpainting_lama_2025jan.onnx):
# inputs image [batch,3,512,512] float, mask [batch,1,512,512] float;
# image scaled by ~1/255 (upstream lama.py uses 0.00392, swapRB=False),
# mask binarised to 0/1; output float in 0..255 range.
_DEFAULT_INPUT_SIZE = (512, 512)  # (width, height)


def _resolve(explicit=None, cwd=None):
    """Return (path_or_None, source). Never downloads, never loads a model."""
    if explicit:
        return Path(explicit).expanduser(), "argument"
    env = os.environ.get(MODEL_ENV_VAR)
    if env:
        return Path(env).expanduser(), f"env {MODEL_ENV_VAR}"
    models_dir = os.environ.get(MODELS_DIR_ENV_VAR)
    if models_dir:
        cand = Path(models_dir).expanduser() / "lama" / "lama.onnx"
        if cand.is_file():
            return cand, f"env {MODELS_DIR_ENV_VAR}"
    local = (Path(cwd) if cwd else Path.cwd()) / LOCAL_MODEL_REL
    if local.is_file():
        return local, "models/lama.onnx"
    return None, "models/lama.onnx"


def resolve_model_path(model_path=None, cwd=None) -> Path | None:
    path, _ = _resolve(model_path, cwd)
    return path


def lama_provider_info(model_path=None) -> ProviderInfo:
    """Truthful availability without loading weights or downloading."""
    import importlib.util

    if importlib.util.find_spec("onnxruntime") is None:
        return ProviderInfo(
            id=PROVIDER_ID, kind="inpaint", version="1", licence_spdx="Apache-2.0",
            vram_estimate_mb=0, status="unavailable",
            reason="onnxruntime not installed; install project dependencies to use lama-onnx",
        )
    path, source = _resolve(model_path)
    if path is None:
        return ProviderInfo(
            id=PROVIDER_ID, kind="inpaint", version="1", licence_spdx="Apache-2.0",
            vram_estimate_mb=0, status="missing_weights",
            reason=(
                "LaMa ONNX weights not found; set SEMENT_LAMA_MODEL, set "
                "SEMENT_MODELS_DIR (expecting $SEMENT_MODELS_DIR/lama/lama.onnx), "
                "or place the model at models/lama.onnx under the working "
                "directory (no runtime download)"
            ),
        )
    if not path.is_file():
        return ProviderInfo(
            id=PROVIDER_ID, kind="inpaint", version="1", licence_spdx="Apache-2.0",
            vram_estimate_mb=0, status="missing_weights",
            reason=f"LaMa ONNX weights not found at {path} (from {source})",
        )
    return ProviderInfo(
        id=PROVIDER_ID, kind="inpaint", version="1", licence_spdx="Apache-2.0",
        vram_estimate_mb=0, status="available", reason=None,
    )


provider_info = lama_provider_info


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
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return arr


def _shape_of(item):
    shape = getattr(item, "shape", None)
    if shape is None and isinstance(item, dict):
        shape = item.get("shape")
    return list(shape) if shape else []


def _input_size(param, inputs) -> tuple[int, int]:
    """(width, height) from params override, else session image input shape."""
    size = param.get("model_size", param.get("input_size"))
    if size:
        if isinstance(size, int):
            return int(size), int(size)
        if len(size) == 2:
            return int(size[0]), int(size[1])
    for name, shape in inputs:
        if name == "image" or (shape and len(shape) == 4 and shape[1] == 3):
            dims = [d for d in shape if isinstance(d, int)]
            if len(dims) >= 4:
                return int(dims[3]), int(dims[2])  # NCHW -> (width, height)
            if len(shape) >= 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                return int(shape[3]), int(shape[2])
            return _DEFAULT_INPUT_SIZE
    return _DEFAULT_INPUT_SIZE


def _square_crop_box(mask: np.ndarray, params: dict) -> tuple[int, int, int, int]:
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    if "pad_px" in params or "context_px" in params:
        pad = int(params.get("pad_px", params.get("context_px", 0)))
    else:
        frac = float(params.get("context_frac", params.get("context", 0.5)))
        pad = int(round(max(bw, bh) * frac))
    side = max(bw, bh) + 2 * pad
    limit = min(h, w)
    if side > limit:
        # A square holding the mask cannot fit; fall back to the whole image.
        return 0, 0, w, h
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    left = min(max(left, 0), w - side)
    top = min(max(top, 0), h - side)
    return left, top, left + side, top + side


def _release(session) -> None:
    for name in ("close", "release"):
        fn = getattr(session, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
            return


class LamaOnnxProvider:
    """LaMa inpainting via a local ONNX file. Runtime never downloads.

    session/session_factory injection exists for tests (no weights needed);
    otherwise one CPU InferenceSession is created and cached on the instance
    (ADR-0009), released via unload().
    """

    def __init__(self, model_path=None, session=None, session_factory=None):
        self._model_path = model_path
        self._session = session
        self._session_factory = session_factory
        self._sha256_cache: str | None = None
        self._sha256_done = False
        self._cached_session = None
        if session is not None or session_factory is not None:
            self.info = ProviderInfo(
                id=PROVIDER_ID, kind="inpaint", version="1", licence_spdx="Apache-2.0",
                vram_estimate_mb=0, status="available", reason=None,
            )
        else:
            self.info = lama_provider_info(model_path)

    def _model_sha256(self) -> str | None:
        if self._sha256_done:
            return self._sha256_cache
        self._sha256_done = True
        path, _ = _resolve(self._model_path)
        if path is not None and path.is_file():
            try:
                self._sha256_cache = _sha256_file(path)
            except OSError:
                self._sha256_cache = None
        return self._sha256_cache

    def unload(self) -> None:
        """Drop the cached ONNX session (injected sessions included)."""
        session = self._cached_session if self._cached_session is not None else self._session
        self._cached_session = None
        self._session = None
        if session is not None:
            _release(session)

    close = unload
    reset = unload

    def _create_session(self):
        if self._session is not None:
            return self._session, False
        if self._cached_session is not None:
            return self._cached_session, False
        if self._session_factory is not None:
            self._cached_session = self._session_factory()
            return self._cached_session, False
        path, source = _resolve(self._model_path)
        if path is None or not path.is_file():
            where = f" at {path} (from {source})" if path else " (no SEMENT_LAMA_MODEL, no SEMENT_MODELS_DIR/lama/lama.onnx, no models/lama.onnx)"
            raise FileNotFoundError(f"LaMa ONNX weights not found{where}")
        import onnxruntime as ort

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._cached_session = session
        return session, False

    def inpaint(self, image, mask, params=None, **kwargs):
        merged: dict = {}
        if isinstance(params, dict):
            merged.update(params)
        merged.update(kwargs)

        img = _as_uint8_bgr(image)
        m = to_bool_mask(mask, img.shape[:2])
        metrics: dict = {
            "provider": PROVIDER_ID,
            "provider_id": PROVIDER_ID,
            "degraded": False,
            "masked_pixels": int(m.sum()),
            "model_sha256": self._model_sha256(),
            "crop_box": None,
            "model_input_size": list(_DEFAULT_INPUT_SIZE),
        }
        if not m.any():
            return img.copy(), None, metrics

        session, created = self._create_session()
        try:
            inputs = [(getattr(i, "name", None), _shape_of(i)) for i in session.get_inputs()]
            names = [n for n, _ in inputs]
            image_name = "image" if "image" in names else (names[0] if names else "image")
            if "mask" in names:
                mask_name = "mask"
            elif len(names) > 1:
                mask_name = names[1]
            else:
                mask_name = "mask"

            width, height = _input_size(merged, inputs)
            metrics["model_input_size"] = [width, height]
            metrics["input_names"] = [image_name, mask_name]

            x0, y0, x1, y1 = _square_crop_box(m, merged)
            metrics["crop_box"] = [x0, y0, x1, y1]
            crop = img[y0:y1, x0:x1]
            crop_mask = m[y0:y1, x0:x1]
            cw, ch = x1 - x0, y1 - y0

            resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
            resized_mask = cv2.resize(
                crop_mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
            )
            # Verified normalisation: BGR order preserved (swapRB=False),
            # image * (1/255), mask binarised to 0/1 float32.
            image_blob = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            mask_blob = (resized_mask > 0).astype(np.float32)[None, None]

            t0 = time.perf_counter()
            outputs = session.run(None, {image_name: image_blob, mask_name: mask_blob})
            metrics["inference_ms"] = float((time.perf_counter() - t0) * 1000.0)

            out = _output_image(outputs)
            pixel_art = (
                merged.get("kind") == "pixel_art"
                or merged.get("image_kind") == "pixel_art"
                or merged.get("source_kind") == "pixel_art"
                or bool(merged.get("pixel_art"))
            )
            interp = cv2.INTER_NEAREST if pixel_art else cv2.INTER_LINEAR
            back = cv2.resize(out, (cw, ch), interpolation=interp)
            candidate = img.copy()
            region = candidate[y0:y1, x0:x1]
            region[crop_mask] = back[crop_mask]
            candidate[y0:y1, x0:x1] = region
            return candidate, None, metrics
        finally:
            # Session stays cached on the instance (ADR-0009); unload() drops it.
            session = None

    __call__ = inpaint


def _output_image(outputs) -> np.ndarray:
    """First/image output only; handles NCHW, CHW and HWC arrays."""
    if isinstance(outputs, dict):
        for key in ("output", "image", "result"):
            if key in outputs:
                outputs = outputs[key]
                break
        else:
            outputs = next(iter(outputs.values()))
    arr = np.asarray(outputs[0] if isinstance(outputs, (list, tuple)) else outputs)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = arr.transpose(1, 2, 0)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    arr = arr[:, :, :3]
    # Verified: this model's output is already in the 0..255 range.
    return np.clip(arr, 0, 255).astype(np.uint8)


# friendly alias
LamaProvider = LamaOnnxProvider
