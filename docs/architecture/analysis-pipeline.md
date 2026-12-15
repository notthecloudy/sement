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

## Landed (grounding-sam provider, ADR-0002 + E1 outcome)

```
image → Grounding DINO tiny (fp16; labels sent with trailing period) → boxes
      → detector released (del + cuda empty_cache)
      → SAM 2.1 hiera-small fp16 (box prompts) → masks
      → appearance + confidence (detection score aliased to label; SAM predicted_iou raw)
      → regions appended (all attached to first character) with provider provenance
```

- Env resolution (never downloads): `SEMENT_GDINO_MODEL` → local snapshot of
  `IDEA-Research/grounding-dino-tiny`; `SEMENT_SAM2_MODEL` → local snapshot of
  `facebook/sam2.1-hiera-small`; each must contain `config.json`. Missing →
  `missing_weights`; weights present but torch/transformers/torchvision absent →
  `unavailable` (transformers Sam2Processor hard-requires torchvision 0.21.0).
- **Trailing period is load-bearing:** `"person."` scored 0.925 vs `"person"` 0.044
  in E1. Provider appends `.` to every label.
- Sequential unload: GDINO runs for all prompts, is released, then SAM loads —
  one GPU model resident at a time. Measured stage peaks: GDINO 1055 MB, SAM 293 MB.
- **Single-character assumption:** all regions attach to `characters[0]`; engine
  warns "single-figure assumption…". Multi-character splitting is not implemented.
- Entry points: CLI `analyse --labels …`, MCP `analyse`, `Engine.analyse`.
  In-product smoke reproduced E1 photo scores exactly (see
  [../evaluation/results.md](../evaluation/results.md)).

Rules unchanged: manual import/correction always available as fallback and for
CPU-only use (manual box = documented CPU detector fallback). OWLv2-base kept as
detector fallback; MobileSAM as CPU segmenter fallback — both planned, neither landed.

No part parser in critical path (SCHP/AnimeIns comparison-only, licence paper trail incomplete). Parts synthesised from detector boxes (+ future pose boxes) → SAM prompts. Face landmarks optional later (MediaPipe CPU, manual-point fallback).

Pixel-art caution (now measured, [../evaluation/results.md](../evaluation/results.md)): SAM resizes to 1024² and small-part prompts collapse on the pixel-art synthetic (hair→whole head, arm→torso). No pixel-art ML claim; manual masks only.
