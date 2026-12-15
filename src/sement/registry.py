from __future__ import annotations

from .providers.base import ProviderInfo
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
    ProviderInfo(
        id="sd2-inpaint", kind="inpaint", version="0", licence_spdx="OpenRAIL-M",
        vram_estimate_mb=0, status="missing_weights",
        reason="weights not installed; ML inpainters are out of scope for the deterministic core",
    ),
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


def get_provider(provider_id: str):
    """Instantiate an available provider object, or None if unavailable/unknown."""
    provider_id = canonical_provider_id(provider_id)
    info = get_provider_info(provider_id)
    if info is None or info.status != "available":
        return None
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


def provider_object(provider_id: str):
    return get_provider(provider_id)
