from __future__ import annotations

from .providers.base import ProviderInfo
from .providers.classical import ClassicalTeleaProvider
from .providers.manual import ManualProvider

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
    ProviderInfo(
        id="grounding-sam", kind="segment", version="0", licence_spdx="Apache-2.0",
        vram_estimate_mb=0, status="missing_weights",
        reason="weights not installed; ML segmenters are out of scope for the deterministic core",
    ),
    ProviderInfo(
        id="sd2-inpaint", kind="inpaint", version="0", licence_spdx="OpenRAIL-M",
        vram_estimate_mb=0, status="missing_weights",
        reason="weights not installed; ML inpainters are out of scope for the deterministic core",
    ),
]


def get_provider_info(provider_id: str) -> ProviderInfo | None:
    for p in PROVIDERS:
        if p.id == provider_id:
            return p
    return None


def is_available(provider_id: str) -> bool:
    info = get_provider_info(provider_id)
    return bool(info and info.status == "available")


def capabilities() -> list[ProviderInfo]:
    """Availability snapshot. Pure/local: downloads nothing, loads no models."""
    return list(PROVIDERS)


def capabilities_dict() -> list[dict]:
    return [p.to_dict() for p in PROVIDERS]


def get_provider(provider_id: str):
    """Instantiate an available provider object, or None if unavailable/unknown."""
    info = get_provider_info(provider_id)
    if info is None or info.status != "available":
        return None
    if provider_id == "manual":
        return ManualProvider()
    if provider_id == "classical-telea":
        return ClassicalTeleaProvider()
    return None  # core-color/core-warp are engine-internal deterministic ops


def provider_object(provider_id: str):
    return get_provider(provider_id)
