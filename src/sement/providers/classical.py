from __future__ import annotations

from ..ops.inpaint_classical import inpaint_classical
from .base import ProviderInfo


class ClassicalTeleaProvider:
    def __init__(self):
        self.info = ProviderInfo(
            id="classical-telea",
            kind="inpaint",
            version="1",
            licence_spdx="Apache-2.0",
            vram_estimate_mb=0,
            status="available",
            reason=None,
        )

    def inpaint(self, image, mask, params=None, **kwargs):
        return inpaint_classical(image, mask, params, **kwargs)

    __call__ = inpaint


# friendly alias
ClassicalProvider = ClassicalTeleaProvider
