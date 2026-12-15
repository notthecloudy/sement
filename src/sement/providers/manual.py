from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..appearance import compute_appearance
from ..schema import Appearance, Confidence, InvalidRegionError, Provenance, Region, is_custom_label
from .base import ProviderInfo


@dataclass
class ManualMask:
    label: str
    character_id: str | None
    mask: np.ndarray  # uint8 0/255
    mask_bytes: bytes
    bbox: list[int]
    region_id: str | None = None


def _read_mask(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        # Pillow fallback (palette/alpha modes cv2 mishandles)
        from PIL import Image

        with Image.open(path) as im:
            arr = np.array(im.convert("L"))
        return ((arr > 127).astype(np.uint8)) * 255
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            alpha = arr[:, :, 3]
            if alpha.max() > 0:
                arr = alpha
            else:
                arr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return ((arr > 127).astype(np.uint8)) * 255


def _bbox(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise InvalidRegionError("mask is empty")
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def load_mask_entries(source) -> tuple[list[dict], Path | None]:
    """Accept a JSON path, a list, or {'masks': [...]}. Returns (entries, base_dir)."""
    if isinstance(source, (list, tuple)):
        return list(source), None
    path = Path(source)
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        entries = data.get("masks") or data.get("regions") or data.get("entries") or []
    else:
        entries = data
    return list(entries), path.parent


class ManualProvider:
    """Import external mask PNGs + labels JSON. Always available, no model."""

    def __init__(self):
        self.info = ProviderInfo(
            id="manual",
            kind="segment",
            version="1",
            licence_spdx="Apache-2.0",
            vram_estimate_mb=0,
            status="available",
            reason=None,
        )

    def load_masks(self, masks_json, image=None, start_index: int = 1) -> list[ManualMask]:
        entries, base = load_mask_entries(masks_json)
        out: list[ManualMask] = []
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict) or "label" not in entry or "mask" not in entry:
                raise InvalidRegionError(f"mask entry needs label+mask: {entry!r}")
            label = str(entry["label"]).strip()
            mask_path = Path(str(entry["mask"]))
            if not mask_path.is_absolute():
                candidates = []
                if base is not None:
                    candidates.append(base / mask_path)
                candidates.append(Path.cwd() / mask_path)
                candidates.append(mask_path)
                mask_path = next((c for c in candidates if c.exists()), candidates[0])
            mask = _read_mask(mask_path)
            if image is not None and mask.shape != image.shape[:2]:
                mask = cv2.resize(
                    mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            ok, enc = cv2.imencode(".png", mask)
            if not ok:
                raise InvalidRegionError(f"cannot encode mask {mask_path}")
            mask_bytes = enc.tobytes()
            region_id = entry.get("id") or entry.get("region_id") or f"region-{start_index + i}"
            out.append(
                ManualMask(
                    label=label,
                    character_id=entry.get("character_id"),
                    mask=mask,
                    mask_bytes=mask_bytes,
                    bbox=_bbox(mask),
                    region_id=str(region_id),
                )
            )
        return out

    def import_masks(self, masks_json, store=None, image=None, existing_ids=(), start_index: int = 1) -> list[Region]:
        masks = self.load_masks(masks_json, image=image, start_index=start_index)
        regions: list[Region] = []
        used = set(existing_ids)
        for mm in masks:
            rid = mm.region_id or f"region-{start_index + len(regions)}"
            if rid in used:
                suffix = 1
                while f"{rid}-{suffix}" in used:
                    suffix += 1
                rid = f"{rid}-{suffix}"
            used.add(rid)
            if store is not None:
                blob = store.put_bytes(mm.mask_bytes)
            else:
                blob = hashlib.sha256(mm.mask_bytes).hexdigest()
            params_hash = hashlib.sha256(
                mm.mask_bytes + mm.label.encode() + str(mm.character_id).encode()
            ).hexdigest()
            appearance = None
            if image is not None:
                appearance = Appearance(**compute_appearance(image, mm.mask))
            regions.append(
                Region(
                    id=rid,
                    character_id=mm.character_id,
                    label=mm.label,
                    custom=is_custom_label(mm.label),
                    mask_blob=blob,
                    bbox=mm.bbox,
                    depth_rank=0,
                    visible=True,
                    occluded_by=[],
                    confidence=Confidence(detection=None, label=None, mask_iou_pred=None),
                    appearance=appearance,
                    stale=False,
                    provenance=Provenance(
                        source="manual",
                        provider_id="manual",
                        provider_version="1",
                        params_hash=params_hash,
                        op_id=None,
                    ),
                )
            )
        return regions

    # SegmentProvider-style entry points (manual = supplied masks)
    def segment(self, image, masks_json=None, **kwargs):
        if masks_json is None:
            raise InvalidRegionError("ManualProvider.segment requires masks_json")
        return self.import_masks(masks_json, image=image, **kwargs)

    load = load_masks
