# Limitations (current, code-verified)

- **No ML providers landed.** `grounding-sam`/`sd2-inpaint` registry entries are `missing_weights` placeholders; segmentation = manual mask import only; fill = classical Telea only. LaMa not in registry yet.
- **No GUI, no MCP server.** CLI + preview PNGs only. Gradio/Tauri/MCP are planned (see framework-comparison, mcp-design).
- **Warp has no re-layering.** Warped limb does not re-occlude/reveal neighbouring regions correctly; holes are Telea-filled + flagged, neighbouring masks go stale. Scale limited to [0.7,1.6]; only `hole_fill=classical` path exists.
- **Pixel-art untested on real assets.** Nearest-neighbour warp path exists (`kind=pixel_art`), but only synthetic fixtures exercised; SAM/ML pixel-art behaviour unmeasured (E1).
- **Confidence uncalibrated.** Single 0.45 gate on detection/label; research 0.75 tier not implemented; `mask_iou_pred` never produced by landed providers (manual = all null).
- **No blob GC.** Discarded previews cleaned best-effort; truncated redo-tail and superseded op blobs accumulate in CAS forever.
- **No branching undo.** Linear history; commit-after-undo destroys redo tail.
- **Export = PNG only.** No zip/project archive export in code.
- **`pending.json` fragility.** Corrupt file silently treated as empty; no per-result integrity check beyond head_op.
- **Single-op plans only.** No chained multi-op plans, no plugin loading, visible masks only (no amodal).
