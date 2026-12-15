from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class ProviderInfo:
    id: str
    kind: str
    version: str = "1"
    licence_spdx: str = "unknown"
    vram_estimate_mb: int = 0
    status: str = "available"  # available | missing_weights | missing | unavailable
    reason: str | None = None

    @property
    def license_spdx(self) -> str:
        return self.licence_spdx

    # dict-style read access (info["status"]) alongside attribute access
    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)

    def keys(self):
        return self.to_dict().keys()

    def items(self):
        return self.to_dict().items()

    def __contains__(self, key):
        return key in self.to_dict()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "version": self.version,
            "licence_spdx": self.licence_spdx,
            "vram_estimate_mb": self.vram_estimate_mb,
            "status": self.status,
            "reason": self.reason,
        }


@runtime_checkable
class SegmentProvider(Protocol):
    info: ProviderInfo

    def segment(self, image, prompt=None, **kwargs): ...


@runtime_checkable
class InpaintProvider(Protocol):
    info: ProviderInfo

    def inpaint(self, image, mask, params=None, **kwargs): ...


@runtime_checkable
class SessionProvider(Protocol):
    """Optional session lifecycle for cached providers (ProviderSessionManager).

    ``unload()`` releases resident model handles; ``reset`` is an alias used
    when a call has poisoned the session. Providers are not required to
    implement this — the manager duck-types unload/close/release hooks.
    """

    info: ProviderInfo

    def unload(self): ...
