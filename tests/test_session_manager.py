import os

import pytest

from sement import registry
from sement.providers.base import ProviderInfo
from sement.registry import ProviderSessionManager, get_provider
from sement.schema import ProviderFailedError


class FakeProvider:
    def __init__(self, pid, est):
        self.info = ProviderInfo(id=pid, kind="inpaint", version="1",
                                   licence_spdx="Apache-2.0",
                                   vram_estimate_mb=est, status="available")
        self.unloaded = False
        self.calls = 0

    def ok(self, value=None):
        self.calls += 1
        return value if value is not None else "ok"

    def boom(self):
        raise RuntimeError("provider exploded")

    def unload(self):
        self.unloaded = True


def _infos(spec):
    def info_fn(pid):
        if pid not in spec:
            return None
        est, status = spec[pid]
        return ProviderInfo(id=pid, kind="inpaint", version="1",
                            licence_spdx="Apache-2.0", vram_estimate_mb=est,
                            status=status,
                            reason=None if status == "available" else "nope")
    return info_fn


def _manager(spec, budget=6144):
    made = []

    def factory(pid):
        inst = FakeProvider(pid, spec[pid][0])
        made.append(inst)
        return inst

    mgr = ProviderSessionManager(budget_mb=budget, info_fn=_infos(spec),
                                 factory_fn=factory)
    return mgr, made


def test_get_caches_instance_factory_once():
    mgr, made = _manager({"fake-a": (100, "available")})
    first = mgr.get("fake-a")
    second = mgr.get("fake-a")
    assert first is second
    assert len(made) == 1
    assert mgr.cached_ids() == ["fake-a"]
    assert mgr.total_estimated_mb == 100


def test_call_success_keeps_cache():
    mgr, made = _manager({"fake-a": (100, "available")})
    assert mgr.call("fake-a", "ok", 42) == 42
    assert mgr.cached_ids() == ["fake-a"]
    assert len(made) == 1


def test_call_exception_evicts_and_next_get_reinstantiates():
    mgr, made = _manager({"fake-a": (100, "available")})
    with pytest.raises(RuntimeError, match="exploded"):
        mgr.call("fake-a", "boom")
    assert mgr.cached_ids() == []
    assert made[0].unloaded is True
    again = mgr.get("fake-a")
    assert again is not made[0]
    assert len(made) == 2


def test_lru_eviction_under_tiny_budget_unloads_evicted():
    spec = {"a": (100, "available"), "b": (100, "available"), "c": (100, "available")}
    mgr, made = _manager(spec, budget=250)
    a = mgr.get("a")
    b = mgr.get("b")
    assert mgr.get("a") is a  # touch: a is MRU, b becomes LRU
    c = mgr.get("c")  # 300 > 250: evict LRU (b) with unload hook
    assert b.unloaded is True
    assert a.unloaded is False
    assert c.unloaded is False
    assert set(mgr.cached_ids()) == {"a", "c"}
    assert mgr.total_estimated_mb == 200


def test_over_budget_single_provider_raises_provider_failed():
    mgr, made = _manager({"big": (5000, "available")}, budget=250)
    with pytest.raises(ProviderFailedError) as ei:
        mgr.get("big")
    assert ei.value.code == "E_PROVIDER_FAILED"
    assert "big" in str(ei.value) and "5000" in str(ei.value) and "250" in str(ei.value)
    assert made == []  # never instantiated
    assert mgr.cached_ids() == []


def test_unavailable_and_unknown_return_none_without_instantiation():
    mgr, made = _manager({"off": (0, "missing_weights")})
    assert mgr.get("off") is None
    assert mgr.get("unknown-id") is None
    assert made == []


def test_release_and_reset_all_unload():
    mgr, made = _manager({"a": (10, "available"), "b": (10, "available")})
    a = mgr.get("a")
    mgr.release("a")
    assert a.unloaded is True
    assert mgr.cached_ids() == []
    b = mgr.get("b")
    mgr.reset_all()
    assert b.unloaded is True
    assert mgr.cached_ids() == []
    assert mgr.total_estimated_mb == 0


def test_alias_canonicalized_before_lookup():
    mgr, made = _manager({"sd-inpaint": (2160, "available")})
    inst = mgr.get("sd")
    assert inst is not None
    assert mgr.cached_ids() == ["sd-inpaint"]
    assert mgr.get("sd-inpaint") is inst
    assert len(made) == 1


def test_budget_from_env(monkeypatch):
    monkeypatch.setenv("SEMENT_VRAM_BUDGET_MB", "321")
    assert ProviderSessionManager().budget_mb == 321
    monkeypatch.setenv("SEMENT_VRAM_BUDGET_MB", "not-a-number")
    assert ProviderSessionManager().budget_mb == 6144
    monkeypatch.delenv("SEMENT_VRAM_BUDGET_MB", raising=False)
    assert ProviderSessionManager().budget_mb == 6144


def test_get_provider_delegates_to_default_manager(monkeypatch):
    registry.default_session_manager.reset_all()
    spec = {"fake-a": (10, "available")}
    made = []

    def factory(pid):
        inst = FakeProvider(pid, 10)
        made.append(inst)
        return inst

    monkeypatch.setattr(registry, "get_provider_info", _infos(spec))
    monkeypatch.setattr(registry, "_instantiate_provider", factory)
    try:
        first = get_provider("fake-a")
        second = get_provider("fake-a")
        assert first is second
        assert len(made) == 1
        assert registry.default_session_manager.cached_ids() == ["fake-a"]
    finally:
        registry.default_session_manager.reset_all()
    assert made[0].unloaded is True


class _FlakySegmentProvider:
    """First segment() call overall explodes; fresh instances succeed."""

    def __init__(self, made, state):
        self.info = ProviderInfo(id="grounding-sam", kind="segment", version="1",
                                 licence_spdx="Apache-2.0", vram_estimate_mb=1100,
                                 status="available")
        self.unloaded = False
        self._state = state
        made.append(self)

    def segment(self, image, labels, threshold=0.25):
        self._state["calls"] += 1
        if self._state["calls"] == 1:
            raise RuntimeError("segment exploded")
        import cv2
        import numpy as np
        from types import SimpleNamespace

        from sement.schema import Confidence, Provenance

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[4:20, 4:20] = 255
        ok, enc = cv2.imencode(".png", mask)
        assert ok
        return [SimpleNamespace(
            label=labels[0], mask=mask, mask_bytes=enc.tobytes(),
            bbox=[4, 4, 20, 20],
            confidence=Confidence(detection=0.9, label=None, mask_iou_pred=0.9),
            character_id=None,
            provenance=Provenance(source="model", provider_id="grounding-sam",
                                  provider_version="1", params_hash="ph"))]

    def unload(self):
        self.unloaded = True


def test_engine_analyse_provider_exception_evicts_session(shirt_project, monkeypatch):
    import sement.engine as engine_mod

    engine = shirt_project["engine"]
    made = []
    state = {"calls": 0}

    def info_fn(pid):
        return ProviderInfo(id="grounding-sam", kind="segment", version="1",
                            licence_spdx="Apache-2.0", vram_estimate_mb=1100,
                            status="available")

    mgr = ProviderSessionManager(
        budget_mb=6144, info_fn=info_fn,
        factory_fn=lambda pid: _FlakySegmentProvider(made, state))
    monkeypatch.setattr(registry, "default_session_manager", mgr)
    monkeypatch.setattr(engine_mod, "get_provider_info", info_fn)
    # engine.get_provider is the real registry function: it delegates to the
    # (patched) default manager, so instances flow through its cache.

    before = engine.manifest.model_dump(mode="json")
    try:
        with pytest.raises(RuntimeError, match="segment exploded"):
            engine.analyse(["hair"], provider_id="grounding-sam")
        # ADR-0009: exception evicts the cache entry, original error intact
        assert mgr.cached_ids() == []
        assert made[0].unloaded is True
        # no project mutation on the failure path
        assert engine.manifest.model_dump(mode="json") == before

        result = engine.analyse(["hair"], provider_id="grounding-sam")
        assert [p.prompt for p in result["proposals"]] == ["hair"]
        assert len(made) == 2  # fresh instance instantiated after eviction
        # success does not evict
        assert mgr.cached_ids() == ["grounding-sam"]
        assert made[1].unloaded is False
    finally:
        mgr.reset_all()


def test_sd_estimate_is_2160_peak():
    from sement.providers.sd_inpaint import VRAM_ESTIMATE_MB, sd_provider_info

    assert VRAM_ESTIMATE_MB == 2160
    monkeypatch_delenv = os.environ.pop("SEMENT_SD_INPAINT_MODEL", None)
    try:
        assert sd_provider_info().vram_estimate_mb == 2160
    finally:
        if monkeypatch_delenv is not None:
            os.environ["SEMENT_SD_INPAINT_MODEL"] = monkeypatch_delenv
