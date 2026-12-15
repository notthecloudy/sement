import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from sement.engine import Engine
from sement.providers.sd_inpaint import (
    SdInpaintProvider,
    _crop_box,
    _model_input_size,
    sd_provider_info,
)
from sement.registry import capabilities_dict, get_provider, get_provider_info, is_available
from sement.schema import ProviderMissingError


class FakeGenerator:
    def __init__(self):
        self.device = None
        self.seed = None

    def manual_seed(self, seed):
        self.seed = int(seed)
        return self


class FakePipeline:
    """Records setup + call kwargs; returns a solid RGB PIL image (10, 20, 30)."""

    def __init__(self, value_rgb=(10, 20, 30)):
        self.value_rgb = value_rgb
        self.setup_calls = []
        self.call_kwargs = None

    def enable_attention_slicing(self):
        self.setup_calls.append("attention_slicing")

    def to(self, device):
        self.setup_calls.append(f"to:{device}")
        return self

    def enable_sequential_cpu_offload(self):
        self.setup_calls.append("sequential_cpu_offload")

    def __call__(self, **kwargs):
        self.call_kwargs = kwargs
        image = kwargs["image"]
        out = Image.new("RGB", image.size, self.value_rgb)
        return SimpleNamespace(images=[out])


def _image(value=255, h=64, w=64):
    return np.full((h, w, 3), value, dtype=np.uint8)


def _mask(h=64, w=64, y0=16, y1=48, x0=16, x1=48):
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def _fake_provider(model_dir=None):
    pipe = FakePipeline()
    seen = {}

    def factory(arg):
        seen["model_dir"] = arg
        return pipe

    provider = SdInpaintProvider(
        model_dir=model_dir, pipeline_factory=factory,
        generator_factory=lambda seed: FakeGenerator().manual_seed(seed),
    )
    return provider, pipe, seen


def _model_dir(tmp_path, index=b'{"_class_name": "dummy"}'):
    d = tmp_path / "sd-model"
    d.mkdir(exist_ok=True)
    if index is not None:
        (d / "model_index.json").write_bytes(index)
    return d


# --- 1. registry / availability (env-driven, weights-first) ---

def test_registry_env_unset_is_missing_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_SD_INPAINT_MODEL", raising=False)
    info = get_provider_info("sd-inpaint")
    assert info.status == "missing_weights"
    assert "SEMENT_SD_INPAINT_MODEL" in info.reason
    assert "stable-diffusion-v1-5/stable-diffusion-inpainting" in info.reason
    assert info.id == "sd-inpaint"
    assert info.kind == "inpaint"
    assert info.licence_spdx == "CreativeML-OpenRAIL-M"
    assert info.vram_estimate_mb == 2160  # measured load+infer peak (ADR-0009)
    assert is_available("sd-inpaint") is False
    assert get_provider("sd-inpaint") is None
    caps = {c["id"]: c for c in capabilities_dict()}
    assert caps["sd-inpaint"]["status"] == "missing_weights"
    assert caps["sd-inpaint"]["licence_spdx"] == "CreativeML-OpenRAIL-M"


@pytest.mark.parametrize("alias", ["sd", "sd-inpaint", "generative", "sd15-inpaint"])
def test_registry_aliases_resolve(tmp_path, monkeypatch, alias):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_SD_INPAINT_MODEL", raising=False)
    info = get_provider_info(alias)
    assert info is not None and info.id == "sd-inpaint"
    assert get_provider(alias) is None  # missing weights: never instantiated


def test_registry_env_nonexistent_dir_is_missing_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SEMENT_SD_INPAINT_MODEL", str(tmp_path / "nope"))
    info = sd_provider_info()
    assert info.status == "missing_weights"
    assert "SEMENT_SD_INPAINT_MODEL" in info.reason


def test_registry_dir_without_model_index_is_missing_weights(tmp_path, monkeypatch):
    d = _model_dir(tmp_path, index=None)
    monkeypatch.setenv("SEMENT_SD_INPAINT_MODEL", str(d))
    info = sd_provider_info()
    assert info.status == "missing_weights"
    assert "model_index.json" in info.reason


def test_registry_dummy_model_index_not_missing_weights(tmp_path, monkeypatch):
    d = _model_dir(tmp_path)
    monkeypatch.setenv("SEMENT_SD_INPAINT_MODEL", str(d))
    info = sd_provider_info()
    # available when torch/diffusers+CUDA present, unavailable otherwise;
    # weights presence must clear the missing_weights state either way.
    assert info.status in {"available", "unavailable"}
    assert info.status != "missing_weights"


def test_engine_fill_sd_alias_missing_weights_raises(shirt_project, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_SD_INPAINT_MODEL", raising=False)
    engine = shirt_project["engine"]
    with pytest.raises(ProviderMissingError):
        engine.build_plan({"op": "fill", "label": "shirt", "provider_id": "sd",
                           "params": {"prompt": "a shirt"}})


def test_engine_plan_time_pixel_art_refusal(tmp_path, monkeypatch):
    import cv2

    monkeypatch.delenv("SEMENT_SD_INPAINT_MODEL", raising=False)
    img_path = tmp_path / "px.png"
    assert cv2.imwrite(str(img_path), _image(200))
    engine = Engine.create(tmp_path / "pxproj", img_path, kind="pixel_art")
    mask_path = tmp_path / "m.png"
    assert cv2.imwrite(str(mask_path), _mask())
    masks_json = tmp_path / "masks.json"
    masks_json.write_text(json.dumps([{"label": "shirt", "mask": str(mask_path)}]))
    engine.import_masks(masks_json)
    with pytest.raises(ValueError, match="pixel_art"):
        engine.build_plan({"op": "fill", "label": "shirt", "provider_id": "sd-inpaint",
                           "params": {"prompt": "hair"}})


# --- 2. fake pipeline: crop/resize math, generator, paste, metrics ---

def test_crop_box_pad_and_clamp():
    m = _mask()  # bbox 16:48 x 16:48 on 64x64; 25% pad = 8px
    assert _crop_box(m > 0) == (8, 8, 56, 56)
    corner = _mask(y0=0, y1=10, x0=0, x1=10)
    x0, y0, x1, y1 = _crop_box(corner > 0)
    assert (x0, y0) == (0, 0)  # clamped to image
    assert (x1, y1) == (12, 12)  # 10 + round(10*0.25)=2


@pytest.mark.parametrize("cw,ch,expected", [
    (48, 48, (256, 256)),      # tiny: upscaled to min 256 long side
    (32, 32, (256, 256)),
    (1000, 500, (512, 256)),  # large: long side capped at 512
    (300, 200, (304, 200)),   # in range: dims rounded to multiple of 8
    (512, 512, (512, 512)),
])
def test_model_input_size_math(cw, ch, expected):
    w, h = _model_input_size(cw, ch)
    assert (w, h) == expected
    assert w % 8 == 0 and h % 8 == 0 and max(w, h) <= 512


def test_fake_pipeline_call_paste_and_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    index_bytes = b'{"_class_name": "StableDiffusionInpaintPipeline"}'
    model_dir = _model_dir(tmp_path, index=index_bytes)
    img = _image(255)
    provider, pipe, seen = _fake_provider(model_dir=model_dir)
    out, uncertainty, metrics = provider.inpaint(
        img, _mask(), {"prompt": "short black hair", "seed": 7})

    assert uncertainty is None
    assert seen["model_dir"] is not None and str(seen["model_dir"]).endswith("sd-model")
    assert pipe.setup_calls == ["attention_slicing", "to:cuda", "sequential_cpu_offload"]

    kw = pipe.call_kwargs
    assert kw["prompt"] == "short black hair"
    assert kw["negative_prompt"] == ""
    assert kw["num_inference_steps"] == 20
    assert kw["guidance_scale"] == 7.5
    assert kw["generator"].seed == 7
    assert kw["image"].size == (256, 256)  # crop 48x48 upscaled, multiple of 8
    assert kw["mask_image"].size == (256, 256)

    # Whole-crop paste: RGB (10,20,30) lands as BGR (30,20,10) across the crop box.
    assert metrics["crop_box"] == [8, 8, 56, 56]
    assert np.all(out[8:56, 8:56] == (30, 20, 10))
    assert np.array_equal(out[:8, :], img[:8, :])  # outside crop untouched

    assert metrics["provider"] == "sd-inpaint"
    assert metrics["provider_id"] == "sd-inpaint"
    assert metrics["model_dir_name"] == "sd-model"  # basename only, no path leak
    assert metrics["model_index_sha256"] == hashlib.sha256(index_bytes).hexdigest()
    assert metrics["seed"] == 7
    assert metrics["steps"] == 20
    assert metrics["guidance"] == 7.5
    assert metrics["model_input_size"] == [256, 256]
    assert metrics["inference_ms"] >= 0
    assert metrics["load_ms"] >= 0
    assert metrics["degraded"] is False
    json.dumps(metrics)  # must be JSON-safe


def test_fake_pipeline_defaults_seed_steps_guidance():
    provider, pipe, _ = _fake_provider()
    _, _, metrics = provider.inpaint(_image(), _mask(), {"prompt": "hair"})
    assert metrics["seed"] == 42
    assert metrics["steps"] == 20
    assert metrics["guidance"] == 7.5
    assert pipe.call_kwargs["generator"].seed == 42


def test_pipeline_cached_across_calls_unload_reloads():
    calls = {"n": 0}
    pipe = FakePipeline()

    def factory(arg):
        calls["n"] += 1
        return pipe

    provider = SdInpaintProvider(
        pipeline_factory=factory,
        generator_factory=lambda seed: FakeGenerator().manual_seed(seed))
    provider.inpaint(_image(), _mask(), {"prompt": "hair"})
    _, _, metrics2 = provider.inpaint(_image(), _mask(), {"prompt": "hair"})
    assert calls["n"] == 1  # loaded once, cached on the instance
    assert "load_ms" not in metrics2  # nothing loaded on the second call
    provider.unload()
    provider.inpaint(_image(), _mask(), {"prompt": "hair"})
    assert calls["n"] == 2


def test_pipeline_instance_injection_without_model_dir(monkeypatch):
    monkeypatch.delenv("SEMENT_SD_INPAINT_MODEL", raising=False)
    pipe = FakePipeline()
    provider = SdInpaintProvider(pipeline=pipe)
    out, _, metrics = provider.inpaint(_image(255), _mask(), {"prompt": "hair", "seed": 3})
    assert out.shape == (64, 64, 3)
    assert metrics["model_dir_name"] is None
    assert metrics["model_index_sha256"] is None
    assert "load_ms" not in metrics  # nothing was loaded in this call


@pytest.mark.parametrize("params", [{}, {"prompt": ""}, {"prompt": "   "}])
def test_prompt_required(params):
    provider, pipe, _ = _fake_provider()
    with pytest.raises(ValueError, match="prompt"):
        provider.inpaint(_image(), _mask(), params)
    assert pipe.call_kwargs is None


def test_pixel_art_refused_by_provider():
    provider, pipe, _ = _fake_provider()
    with pytest.raises(ValueError, match="pixel_art"):
        provider.inpaint(_image(), _mask(), {"prompt": "hair", "kind": "pixel_art"})
    assert pipe.call_kwargs is None


def test_empty_mask_returns_copy_without_pipeline():
    provider, pipe, _ = _fake_provider()
    img = _image(123)
    out, _, metrics = provider.inpaint(
        img, np.zeros((64, 64), dtype=np.uint8), {"prompt": "hair"})
    assert np.array_equal(out, img)
    assert pipe.call_kwargs is None
    assert metrics["crop_box"] is None
    assert metrics["seed"] == 42


def test_inference_runtime_error_wrapped_with_context():
    class OomPipeline(FakePipeline):
        def __call__(self, **kwargs):
            raise RuntimeError("CUDA out of memory")

    provider = SdInpaintProvider(
        pipeline_factory=lambda model_dir: OomPipeline(),
        generator_factory=lambda seed: FakeGenerator().manual_seed(seed))
    with pytest.raises(RuntimeError, match="sd-inpaint"):
        provider.inpaint(_image(), _mask(), {"prompt": "hair"})


# --- 3. real integration (gated) ---

@pytest.mark.skipif(
    not os.environ.get("SEMENT_SD_INPAINT_MODEL"),
    reason="SEMENT_SD_INPAINT_MODEL not set; real SD weights required for integration test",
)
def test_real_sd_synthetic_hole_fill():
    yy, xx = np.mgrid[0:128, 0:128]
    img = np.stack([xx % 256, yy % 256, np.full_like(xx, 128)], axis=-1).astype(np.uint8)
    hole = np.zeros((128, 128), dtype=bool)
    hole[48:80, 48:80] = True
    img[hole] = (255, 0, 255)  # magenta sentinel (BGR) inside the hole
    mask = hole.astype(np.uint8) * 255

    provider = SdInpaintProvider()
    assert provider.info.status == "available", provider.info.reason
    out, _, metrics = provider.inpaint(
        img, mask, {"prompt": "flat anime illustration", "seed": 42, "steps": 20})

    assert out.shape == img.shape
    assert np.isfinite(out).all()
    assert metrics["degraded"] is False
    assert metrics["model_index_sha256"] and len(metrics["model_index_sha256"]) == 64
    assert metrics["seed"] == 42
    inside_changed = np.abs(out[hole].astype(int) - img[hole].astype(int)).mean()
    assert inside_changed > 5
