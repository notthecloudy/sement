# Analysis pipeline

## Current (landed): manual only

```
masks.json ([{label, mask, character_id?, id?}] or {masks:[...]})
  → ManualProvider.load_masks: read PNG (cv2, Pillow fallback), >127 → 0/255,
    nearest-resize to image size if mismatched, bbox xyxy-exclusive
  → import_masks: CAS-put mask PNG, params_hash, appearance stats,
    custom flag vs SEED_LABELS, confidence all-null, provenance manual/1
  → Engine.import_masks: auto-create characters, append regions, save manifest
```

Guaranteed baseline: works with zero weights installed, CPU only. This is the segmentation path the PoC demos run on.

## Planned (pending-E1, ADR-0002)

```
image → Grounding DINO tiny (text/box prompts) → boxes
      → SAM 2.1 hiera-small fp16 (box prompts, sequential load) → masks
      → appearance + confidence (detection, label, mask_iou_pred raw)
      → regions appended with provider provenance
```

Rules: one GPU model resident at a time; detector unloads before segmenter; unavailable stages report `missing_weights`, never substitute silently; manual import/correction always available as fallback path and for CPU-only use (manual box = documented CPU detector fallback). OWLv2-base kept as detector fallback; MobileSAM as CPU segmenter fallback — both planned, neither landed.

No part parser in critical path (SCHP/AnimeIns comparison-only, licence paper trail incomplete). Parts synthesised from detector boxes (+ future pose boxes) → SAM prompts. Face landmarks optional later (MediaPipe CPU, manual-point fallback).

Pixel-art caution: SAM resizes to 1024²; behaviour unmeasured — E1 must measure before any pixel-art ML claim.
