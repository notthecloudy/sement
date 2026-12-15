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


def test_sd_estimate_is_2160_peak():
    from sement.providers.sd_inpaint import VRAM_ESTIMATE_MB, sd_provider_info

    assert VRAM_ESTIMATE_MB == 2160
    monkeypatch_delenv = os.environ.pop("SEMENT_SD_INPAINT_MODEL", None)
    try:
        assert sd_provider_info().vram_estimate_mb == 2160
    finally:
        if monkeypatch_delenv is not None:
            os.environ["SEMENT_SD_INPAINT_MODEL"] = monkeypatch_delenv
