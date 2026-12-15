from __future__ import annotations

import os
import threading
from collections import OrderedDict

from .providers.base import ProviderInfo
from .schema import ProviderFailedError
from .providers.classical import ClassicalTeleaProvider
from .providers.grounding_sam import GroundingSamProvider, grounding_sam_provider_info
from .providers.lama import LamaOnnxProvider, lama_provider_info
from .providers.manual import ManualProvider
from .providers.sd_inpaint import SdInpaintProvider, sd_provider_info

PROVIDER_ALIASES = {
    "lama": "lama-onnx", "classical": "classical-telea",
    "sd": "sd-inpaint", "generative": "sd-inpaint", "sd15-inpaint": "sd-inpaint",
}


def canonical_provider_id(provider_id: str) -> str:
    return PROVIDER_ALIASES.get(str(provider_id), str(provider_id))


# Code-defined registry. capabilities() must never download anything;
# entries without weights report missing_weights honestly.
PROVIDERS: list[ProviderInfo] = [
    ProviderInfo(id="manual", kind="segment", version="1", licence_spdx="Apache-2.0",
                 vram_estimate_mb=0, status="available", reason=None),
    ProviderInfo(id="classical-telea", kind="inpaint", version="1", licence_spdx="Apache-2.0",
                 vram_estimate_mb=0, status="available", reason=None),
    ProviderInfo(id="core-color", kind="color", version="1", licence_spdx="Apache-2.0",
                 vram_estimate_mb=0, status="available", reason=None),
    ProviderInfo(id="core-warp", kind="warp", version="1", licence_spdx="Apache-2.0",
                 vram_estimate_mb=0, status="available", reason=None),
    # Computed at import; capabilities()/get_provider_info() recompute them fresh
    # (env SEMENT_LAMA_MODEL / SEMENT_SD_INPAINT_MODEL may change after import).
    lama_provider_info(),
    sd_provider_info(),
    grounding_sam_provider_info(),
]


def get_provider_info(provider_id: str) -> ProviderInfo | None:
    provider_id = canonical_provider_id(provider_id)
    if provider_id == "lama-onnx":
        return lama_provider_info()
    if provider_id == "sd-inpaint":
        return sd_provider_info()
    if provider_id == "grounding-sam":
        return grounding_sam_provider_info()
    for p in PROVIDERS:
        if p.id == provider_id:
            return p
    return None


def is_available(provider_id: str) -> bool:
    info = get_provider_info(provider_id)
    return bool(info and info.status == "available")


def capabilities() -> list[ProviderInfo]:
    """Availability snapshot. Pure/local: downloads nothing, loads no models."""
    fresh = {"lama-onnx": lama_provider_info, "sd-inpaint": sd_provider_info,
             "grounding-sam": grounding_sam_provider_info}
    return [fresh[p.id]() if p.id in fresh else p for p in PROVIDERS]


def capabilities_dict() -> list[dict]:
    return [p.to_dict() for p in capabilities()]


def _instantiate_provider(provider_id: str):
    """Fresh provider instance for an available id (manager factory seam)."""
    provider_id = canonical_provider_id(provider_id)
    if provider_id == "manual":
        return ManualProvider()
    if provider_id == "classical-telea":
        return ClassicalTeleaProvider()
    if provider_id == "lama-onnx":
        return LamaOnnxProvider()
    if provider_id == "sd-inpaint":
        return SdInpaintProvider()
    if provider_id == "grounding-sam":
        return GroundingSamProvider()
    return None  # core-color/core-warp are engine-internal deterministic ops


def _default_budget_mb() -> int:
    raw = os.environ.get("SEMENT_VRAM_BUDGET_MB")
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return 6144


def _unload_instance(instance) -> None:
    for name in ("unload", "close", "release", "reset"):
        fn = getattr(instance, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
            return


class ProviderSessionManager:
    """In-process cached provider sessions with a VRAM budget (ADR-0009).

    Single-flight: one lock serializes cache lookups and loads. LRU eviction
    by ``vram_estimate_mb`` calls the instance's unload/close/release hook
    (duck-typed) when a new provider would exceed the budget. Any exception
    escaping :meth:`call` evicts that entry so poisoned state is never reused.
    ``info_fn``/``factory_fn`` are injectable for tests; defaults resolve the
    module-level ``get_provider_info``/``_instantiate_provider`` at call time.
    """

    def __init__(self, budget_mb: int | None = None, info_fn=None, factory_fn=None):
        self.budget_mb = int(budget_mb) if budget_mb is not None else _default_budget_mb()
        self._info_fn = info_fn
        self._factory_fn = factory_fn
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, tuple[object, int]]" = OrderedDict()

    def _info(self, provider_id: str):
        fn = self._info_fn or get_provider_info
        return fn(provider_id)

    def _factory(self, provider_id: str):
        fn = self._factory_fn or _instantiate_provider
        return fn(provider_id)

    @property
    def total_estimated_mb(self) -> int:
        with self._lock:
            return sum(est for _inst, est in self._cache.values())

    def cached_ids(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())

    def get(self, provider_id: str):
        """Cached instance if available; None if unavailable/unknown.

        Raises ProviderFailedError when the provider's own estimate exceeds
        the whole budget (never a bare OOM).
        """
        pid = canonical_provider_id(str(provider_id))
        with self._lock:
            hit = self._cache.get(pid)
            if hit is not None:
                self._cache.move_to_end(pid)
                return hit[0]
            info = self._info(pid)
            if info is None or getattr(info, "status", None) != "available":
                return None
            estimate = int(getattr(info, "vram_estimate_mb", 0) or 0)
            if estimate > self.budget_mb:
                raise ProviderFailedError(
                    f"provider {pid!r} estimated VRAM {estimate}MB exceeds "
                    f"budget {self.budget_mb}MB (vram_budget)")
            total = sum(est for _i, est in self._cache.values())
            while self._cache and total + estimate > self.budget_mb:
                _old_id, (old_inst, old_est) = self._cache.popitem(last=False)
                total -= old_est
                _unload_instance(old_inst)
            instance = self._factory(pid)
            if instance is None:
                return None
            self._cache[pid] = (instance, estimate)
            return instance

    def evict(self, provider_id: str) -> None:
        pid = canonical_provider_id(str(provider_id))
        with self._lock:
            entry = self._cache.pop(pid, None)
        if entry is not None:
            _unload_instance(entry[0])

    def release(self, provider_id: str) -> None:
        """Drop a cached session, unloading it (alias of evict)."""
        self.evict(provider_id)

    def reset_all(self) -> None:
        with self._lock:
            entries = list(self._cache.values())
            self._cache.clear()
        for inst, _est in entries:
            _unload_instance(inst)

    def call(self, provider_id: str, method: str, *args, **kwargs):
        pid = canonical_provider_id(str(provider_id))
        instance = self.get(pid)
        if instance is None:
            raise ProviderFailedError(f"provider {pid!r} unavailable")
        try:
            return getattr(instance, method)(*args, **kwargs)
        except BaseException:
            self.evict(pid)
            raise


#: Process-wide default manager; ``get_provider`` delegates here.
default_session_manager = ProviderSessionManager()
DEFAULT_SESSION_MANAGER = default_session_manager


def reset_all_providers() -> None:
    default_session_manager.reset_all()


def get_provider(provider_id: str):
    """Cached available provider instance, or None if unavailable/unknown."""
    return default_session_manager.get(provider_id)


def provider_object(provider_id: str):
    return get_provider(provider_id)
