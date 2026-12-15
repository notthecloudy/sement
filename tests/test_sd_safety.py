"""SD safety-checker policy tests: no network, no weights, fake pipelines only.

Policy under test (see resolve_safety_checker_enabled):
constructor param > SEMENT_SD_SAFETY_CHECKER env ("on"/"off") > default ON.
Flagged-on raises SafetyCheckerBlockedError (E_SAFETY_BLOCKED) and never
returns the checker-blackened frame; unflagged near-black is a RuntimeError.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import sement.engine as engine_mod
from conftest import shirt_image
from sement.providers.base import ProviderInfo
from sement.providers.sd_inpaint import (
    SAFETY_CHECKER_ENV_VAR,
    SafetyCheckerBlockedError,
    SdInpaintProvider,
    resolve_safety_checker_enabled,
)
from sement.schema import ProviderFailedError


@pytest.fixture(autouse=True)
def _clean_safety_env(monkeypatch):
    monkeypatch.delenv(SAFETY_CHECKER_ENV_VAR, raising=False)


class FakeGenerator:
    def __init__(self):
        self.device = None
        self.seed = None

    def manual_seed(self, seed):
        self.seed = int(seed)
        return self


class FakeSafetyPipeline:
    """Stub checker + configurable result form/value; records checker at call."""

    def __init__(self, flags=None, value_rgb=(10, 20, 30), form="namespace"):
        self.safety_checker = object()  # stub checker sentinel
        self.flags = flags
        self.value_rgb = value_rgb
        self.form = form
        self.setup_calls = []
        self.call_kwargs = None
        self.checker_at_call = "unset"

    def enable_attention_slicing(self):
        self.setup_calls.append("attention_slicing")

    def to(self, device):
        self.setup_calls.append(f"to:{device}")
        return self

    def enable_sequential_cpu_offload(self):
        self.setup_calls.append("sequential_cpu_offload")

    def __call__(self, **kwargs):
        self.call_kwargs = kwargs
        self.checker_at_call = self.safety_checker
        out = Image.new("RGB", kwargs["image"].size, self.value_rgb)
        if self.form == "namespace":
            return SimpleNamespace(images=[out], nsfw_content_detected=self.flags)
        if self.form == "tuple":
            return ([out], self.flags)
        if self.form == "tuple_no_flags":
            return (out,)
        if self.form == "dict":
            return {"images": [out], "nsfw_content_detected": self.flags}
        raise AssertionError(f"unknown form {self.form}")


def _provider(pipe, **kw):
    return SdInpaintProvider(
        pipeline_factory=lambda model_dir: pipe,
        generator_factory=lambda seed: FakeGenerator().manual_seed(seed),
        **kw,
    )


def _image(value=255, h=64, w=64):
    return np.full((h, w, 3), value, dtype=np.uint8)


def _mask(h=64, w=64):
    m = np.zeros((h, w), dtype=np.uint8)
    m[16:48, 16:48] = 255
    return m


def _run(provider):
    return provider.inpaint(_image(), _mask(), {"prompt": "hair", "seed": 7})


# --- flagged with checker ON: blocked error, blackened frame never returned ---

def test_flagged_black_frame_on_raises_blocked_error():
    pipe = FakeSafetyPipeline(flags=[True], value_rgb=(0, 0, 0))
    provider = _provider(pipe)
    with pytest.raises(SafetyCheckerBlockedError, match="generation blocked by safety checker") as ei:
        _run(provider)
    assert ei.value.code == "E_SAFETY_BLOCKED"
    assert "E_SAFETY_BLOCKED" in str(ei.value)
    assert isinstance(ei.value, ProviderFailedError)
    assert pipe.checker_at_call is not None  # checker was actually enabled at call


@pytest.mark.parametrize("form", ["namespace", "tuple", "dict"])
def test_flagged_any_form_on_raises_blocked_error(form):
    # Non-black value: blocking is flag-driven, not pixel-driven.
    pipe = FakeSafetyPipeline(flags=[True], form=form)
    with pytest.raises(SafetyCheckerBlockedError, match="E_SAFETY_BLOCKED"):
        _run(_provider(pipe))


def test_unflagged_on_success_metrics_enabled():
    pipe = FakeSafetyPipeline(flags=[False])
    out, uncertainty, metrics = _run(_provider(pipe))
    assert out.shape == (64, 64, 3)
    assert metrics["safety_checker"] == "enabled"
    assert metrics["nsfw_detected"] is False
    assert "safety_checker_warning" not in metrics
    assert pipe.checker_at_call is not None
    json.dumps(metrics)


def test_legacy_no_flags_form_on_success():
    pipe = FakeSafetyPipeline(flags=None, form="tuple_no_flags")
    _, _, metrics = _run(_provider(pipe))
    assert metrics["safety_checker"] == "enabled"
    assert metrics["nsfw_detected"] is False


# --- checker OFF (constructor / env): flagged-capable fake still succeeds ---

def test_disabled_constructor_flagged_fake_succeeds_with_warning():
    pipe = FakeSafetyPipeline(flags=[True])
    provider = _provider(pipe, safety_checker=False)
    out, _, metrics = _run(provider)
    assert out.shape == (64, 64, 3)
    assert pipe.checker_at_call is None
    assert metrics["safety_checker"] == "disabled"
    assert metrics["nsfw_detected"] is None  # null = not checked
    assert "disabled" in metrics["safety_checker_warning"]
    json.dumps(metrics)


def test_disabled_env_flagged_fake_succeeds(monkeypatch):
    monkeypatch.setenv(SAFETY_CHECKER_ENV_VAR, "off")
    pipe = FakeSafetyPipeline(flags=[True])
    _, _, metrics = _run(_provider(pipe))
    assert pipe.checker_at_call is None
    assert metrics["safety_checker"] == "disabled"
    assert "safety_checker_warning" in metrics


def test_constructor_overrides_env(monkeypatch):
    monkeypatch.setenv(SAFETY_CHECKER_ENV_VAR, "off")
    pipe = FakeSafetyPipeline(flags=[False])
    _, _, metrics = _run(_provider(pipe, safety_checker=True))
    assert metrics["safety_checker"] == "enabled"
    assert pipe.checker_at_call is not None

    monkeypatch.setenv(SAFETY_CHECKER_ENV_VAR, "on")
    pipe2 = FakeSafetyPipeline(flags=[True])
    _, _, metrics2 = _run(_provider(pipe2, safety_checker=False))
    assert metrics2["safety_checker"] == "disabled"
    assert pipe2.checker_at_call is None


def test_reused_pipeline_reenable_restores_checker():
    pipe = FakeSafetyPipeline(flags=[False])
    stub = pipe.safety_checker
    _run(_provider(pipe, safety_checker=False))
    assert pipe.checker_at_call is None
    _run(_provider(pipe, safety_checker=True))
    assert pipe.checker_at_call is stub


# --- env / param parsing ---

@pytest.mark.parametrize("raw,expected", [
    (None, True), ("on", True), ("ON", True), (" On ", True),
    ("off", False), ("OFF", False), ("", True),  # empty counts as unset -> default ON
])
def test_env_parsing(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(SAFETY_CHECKER_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(SAFETY_CHECKER_ENV_VAR, raw)
    assert resolve_safety_checker_enabled() is expected


def test_env_invalid_fails_loudly_before_inference(monkeypatch):
    # Documented choice: invalid env raises ValueError; never silently defaults.
    monkeypatch.setenv(SAFETY_CHECKER_ENV_VAR, "banana")
    pipe = FakeSafetyPipeline(flags=[False])
    with pytest.raises(ValueError, match="SEMENT_SD_SAFETY_CHECKER"):
        _run(_provider(pipe))
    assert pipe.call_kwargs is None


def test_constructor_invalid_param_raises():
    with pytest.raises(ValueError, match="on.*off"):
        SdInpaintProvider(safety_checker="maybe")


# --- all-black guard: unflagged black is provider failure, not a block ---

@pytest.mark.parametrize("safety_checker", [True, False])
def test_all_black_unflagged_is_runtime_failure(safety_checker):
    pipe = FakeSafetyPipeline(flags=[False], value_rgb=(0, 0, 0))
    with pytest.raises(RuntimeError, match="generator returned black frame") as ei:
        _run(_provider(pipe, safety_checker=safety_checker))
    assert type(ei.value) is RuntimeError  # distinguishable from E_SAFETY_BLOCKED
    assert not isinstance(ei.value, SafetyCheckerBlockedError)


@pytest.mark.parametrize("value_rgb,blocked", [((0, 0, 1), True), ((0, 0, 2), False)])
def test_black_frame_mean_threshold_boundary(value_rgb, blocked):
    pipe = FakeSafetyPipeline(flags=[False], value_rgb=value_rgb)
    if blocked:  # mean 1/3 < 0.5
        with pytest.raises(RuntimeError, match="black frame"):
            _run(_provider(pipe))
    else:  # mean 2/3 >= 0.5 passes
        out, _, _ = _run(_provider(pipe))
        assert out.shape == (64, 64, 3)


# --- engine level: blocked preview fails, no commit, original recoverable ---

def _engine_stub(monkeypatch, provider):
    info = ProviderInfo(id="sd-inpaint", kind="inpaint", version="1",
                        licence_spdx="CreativeML-OpenRAIL-M", vram_estimate_mb=1300,
                        status="available", reason=None)
    monkeypatch.setattr(engine_mod, "get_provider_info", lambda pid: info)
    monkeypatch.setattr(engine_mod, "get_provider", lambda pid: provider)


def test_engine_blocked_preview_no_commit_original_intact(shirt_project, monkeypatch):
    engine = shirt_project["engine"]
    pipe = FakeSafetyPipeline(flags=[True], value_rgb=(0, 0, 0))
    provider = _provider(pipe)
    _engine_stub(monkeypatch, provider)

    plan = engine.build_plan({"op": "fill", "label": "shirt", "provider_id": "sd-inpaint",
                               "params": {"prompt": "short black hair", "seed": 7}})
    with pytest.raises(SafetyCheckerBlockedError, match="generation blocked by safety checker"):
        engine.execute_plan(plan)
    # preview path (build+execute) fails the same way
    with pytest.raises(SafetyCheckerBlockedError):
        engine.preview({"op": "fill", "label": "shirt", "provider_id": "sd-inpaint",
                        "params": {"prompt": "short black hair", "seed": 7}})

    assert engine.manifest.head_op == -1
    assert engine.manifest.ops == []
    assert engine.list_pending() == []
    assert not engine.pending_path.exists()
    assert np.array_equal(engine.current_array(), shirt_image())
    assert engine.undo() == -1  # nothing committed; undo is a safe no-op
    assert np.array_equal(engine.current_array(), shirt_image())


def test_engine_unflagged_preview_commit_metrics(shirt_project, monkeypatch):
    engine = shirt_project["engine"]
    pipe = FakeSafetyPipeline(flags=[False])
    provider = _provider(pipe)
    _engine_stub(monkeypatch, provider)

    result = engine.preview({"op": "fill", "label": "shirt", "provider_id": "sd-inpaint",
                             "params": {"prompt": "short black hair", "seed": 7}})
    assert result.metrics["safety_checker"] == "enabled"
    assert result.metrics["nsfw_detected"] is False
    engine.commit(result)
    assert engine.manifest.ops[-1].metrics["safety_checker"] == "enabled"
    assert engine.undo() == -1
    assert np.array_equal(engine.current_array(), shirt_image())
