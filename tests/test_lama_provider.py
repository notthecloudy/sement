import os
from types import SimpleNamespace

import numpy as np
import pytest

from sement.providers.lama import LamaOnnxProvider, lama_provider_info, resolve_model_path
from sement.registry import capabilities_dict, get_provider, get_provider_info, is_available
from sement.schema import ProviderMissingError


class FakeSession:
    """Records feeds; returns a constant 0..255 image-only output."""

    def __init__(self, value=200.0, height=32, width=64):
        self.height, self.width = height, width
        self.value = value
        self.feeds = None
        self.closed = False

    def get_inputs(self):
        return [
            SimpleNamespace(name="image", shape=[1, 3, self.height, self.width]),
            SimpleNamespace(name="mask", shape=[1, 1, self.height, self.width]),
        ]

    def run(self, output_names, feeds):
        self.feeds = feeds
        out = np.full((1, 3, self.height, self.width), self.value, dtype=np.float32)
        return [out]

    def close(self):
        self.closed = True


def _image(value=255):
    return np.full((64, 64, 3), value, dtype=np.uint8)


def _mask():
    m = np.zeros((64, 64), dtype=np.uint8)
    m[16:48, 16:48] = 255
    return m


def test_fake_session_shapes_normalization_and_assembly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_LAMA_MODEL", raising=False)
    fake = FakeSession()
    provider = LamaOnnxProvider(session_factory=lambda: fake)
    out, uncertainty, metrics = provider.inpaint(_image(255), _mask())

    assert uncertainty is None
    # Model input size derived from session metadata: shape NCHW [1,3,32,64].
    assert metrics["model_input_size"] == [64, 32]
    image_blob = fake.feeds["image"]
    mask_blob = fake.feeds["mask"]
    assert image_blob.shape == (1, 3, 32, 64)
    assert mask_blob.shape == (1, 1, 32, 64)
    # Normalisation: 255 -> 1.0 in image blob; mask binarised to {0,1}.
    assert float(image_blob.max()) == pytest.approx(1.0)
    assert float(image_blob.min()) == pytest.approx(1.0)
    assert set(np.unique(mask_blob).tolist()) <= {0.0, 1.0}
    assert int((mask_blob > 0).sum()) > 0

    # Candidate assembly: inside mask replaced, outside untouched.
    mask_bool = _mask() > 0
    assert np.all(out[mask_bool] == 200)
    assert np.all(out[~mask_bool] == 255)
    assert metrics["provider_id"] == "lama-onnx"
    assert metrics["provider"] == "lama-onnx"
    assert metrics["degraded"] is False
    assert metrics["model_sha256"] is None  # no weights file injected
    x0, y0, x1, y1 = metrics["crop_box"]
    assert x0 <= 16 and y0 <= 16 and x1 >= 48 and y1 >= 48
    assert (x1 - x0) == (y1 - y0)  # square crop


def test_session_cached_across_calls_unload_reloads():
    made = []

    def factory():
        session = FakeSession()
        made.append(session)
        return session

    provider = LamaOnnxProvider(session_factory=factory)
    provider.inpaint(_image(255), _mask())
    provider.inpaint(_image(255), _mask())
    assert len(made) == 1  # session created once, cached on the instance
    assert made[0].closed is False
    provider.unload()
    assert made[0].closed is True
    provider.inpaint(_image(255), _mask())
    assert len(made) == 2


def test_pixel_art_uses_nearest_back_resize():
    class GradientSession(FakeSession):
        def run(self, output_names, feeds):
            self.feeds = feeds
            grad = np.linspace(0, 255, self.height, dtype=np.float32)
            out = np.broadcast_to(grad[None, None, :, None], (1, 3, self.height, self.width))
            return [np.ascontiguousarray(out)]

    provider = LamaOnnxProvider(session=GradientSession())
    out, _, _ = provider.inpaint(_image(10), _mask(), {"kind": "pixel_art"})
    inside = set(np.unique(out[_mask() > 0]).tolist())
    source_values = {int(v) for v in np.linspace(0, 255, 32)}
    assert inside <= source_values  # nearest: no values beyond source rows


def test_model_resolution_env_beats_cwd(tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "lama.onnx").write_bytes(b"cwd")
    env_model = tmp_path / "env.onnx"
    env_model.write_bytes(b"env")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SEMENT_LAMA_MODEL", str(env_model))
    assert resolve_model_path() == env_model
    monkeypatch.delenv("SEMENT_LAMA_MODEL")
    assert resolve_model_path() == tmp_path / "models" / "lama.onnx"


def test_registry_missing_model_is_missing_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # empty: no models/lama.onnx
    monkeypatch.delenv("SEMENT_LAMA_MODEL", raising=False)
    info = get_provider_info("lama-onnx")
    assert info.status == "missing_weights"
    assert "SEMENT_LAMA_MODEL" in info.reason
    assert info.licence_spdx == "Apache-2.0"
    assert info.kind == "inpaint"
    assert info.vram_estimate_mb == 0
    caps = {c["id"]: c for c in capabilities_dict()}
    assert caps["lama-onnx"]["status"] == "missing_weights"
    assert is_available("lama-onnx") is False
    assert get_provider("lama-onnx") is None
    assert get_provider("lama") is None  # alias resolves, still honestly missing


def test_registry_env_missing_file_reason_is_precise(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    missing = tmp_path / "nope.onnx"
    monkeypatch.setenv("SEMENT_LAMA_MODEL", str(missing))
    info = lama_provider_info()
    assert info.status == "missing_weights"
    assert str(missing) in info.reason


def test_registry_env_existing_file_is_available(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "lama.onnx"
    model.write_bytes(b"placeholder not loaded by registry")
    monkeypatch.setenv("SEMENT_LAMA_MODEL", str(model))
    assert get_provider_info("lama-onnx").status == "available"
    assert is_available("lama") is True


def test_engine_fill_lama_alias_missing_raises(shirt_project, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_LAMA_MODEL", raising=False)
    engine = shirt_project["engine"]
    with pytest.raises(ProviderMissingError):
        engine.build_plan({"op": "fill", "label": "shirt", "provider_id": "lama"})


@pytest.mark.skipif(
    not os.environ.get("SEMENT_LAMA_MODEL"),
    reason="SEMENT_LAMA_MODEL not set; real LaMa weights required for integration test",
)
def test_real_lama_synthetic_hole_fill():
    yy, xx = np.mgrid[0:128, 0:128]
    img = np.stack([xx % 256, yy % 256, np.full_like(xx, 128)], axis=-1).astype(np.uint8)
    hole = np.zeros((128, 128), dtype=bool)
    hole[48:80, 48:80] = True
    img[hole] = (255, 0, 255)  # magenta sentinel inside the hole
    mask = hole.astype(np.uint8) * 255

    provider = LamaOnnxProvider()
    assert provider.info.status == "available", provider.info.reason
    out, _, metrics = provider.inpaint(img, mask)

    assert out.shape == img.shape
    assert np.isfinite(out).all()
    assert metrics["degraded"] is False
    assert metrics["model_sha256"] and len(metrics["model_sha256"]) == 64
    inside_changed = np.abs(out[hole].astype(int) - img[hole].astype(int)).mean()
    assert inside_changed > 5
    assert np.array_equal(out[~hole], img[~hole])
