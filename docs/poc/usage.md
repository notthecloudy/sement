# Usage

All verbs print JSON to stdout; errors are JSON on stderr with exit 1. Run via `uv run python -m sement <verb> ...` (or `uv run sement`). Full flags: `<verb> --help`.

## Synthetic example (mirrors `tests/conftest.py` shirt fixture)

```fish
# 64x64 grey image with blue rect shirt at [16:48,16:48]; mask PNG same rect; masks.json:
# [{"label": "shirt", "mask": "/abs/path/shirt_mask.png"}]
uv run python -m sement init ./proj ./source.png --kind photo
uv run python -m sement import-masks ./proj ./masks.json
# → region-1 {label: shirt, custom: false, bbox: [16,16,48,48]}

# Preview recolour (writes pending + ./proj/preview.png), does NOT commit:
uv run python -m sement recolour ./proj --region region-1 --target "#ff0000"
# → {result_id, plan_hash, degraded: false, metrics{...mean_lab_after...}, committed: false, pending: true}

uv run python -m sement commit ./proj --result <result_id>
uv run python -m sement export ./proj ./out.png
```

## Warp (limb fixture shape: green arm rows 28:36, cols 10:41 in 64x128)

```fish
uv run python -m sement warp ./proj --label arm \
  --anchor "10,32" --tip "40,32" --target-tip "55,32" --preview
# metrics.holes > 0 ⇒ degraded: true, uncertainty blob stored (honest invention)
```

## Analyse (auto masks, grounding-sam)

Requires local weight snapshots + generative extra (env vars below); without
them the provider reports `missing_weights` and no regions are faked.

```fish
export SEMENT_GDINO_MODEL=/path/to/grounding-dino-tiny-snapshot
export SEMENT_SAM2_MODEL=/path/to/sam2.1-hiera-small-snapshot
uv run python -m sement analyse ./proj --labels 'hair,face,"upper clothing"'
# → {regions_created: [{id,label,confidence,bbox}], provider: grounding-sam, warnings}
# single-figure assumption: all regions attach to the first character (warned)
# labels are sent to GDINO with a trailing period (required; see analysis-pipeline)
uv run python -m sement capabilities   # re-run after setting env vars: statuses recomputed per call
```

## Fill tiers / undo / redo / history / discard

```fish
uv run python -m sement fill ./proj --region region-1                        # degraded: true (Telea default)
uv run python -m sement fill ./proj --region region-1 --provider lama-onnx   # learned erase, degraded: false
uv run python -m sement discard ./proj --result <result_id>      # drops pending + unreferenced blobs
uv run python -m sement undo ./proj                              # head_op -= 1
uv run python -m sement redo ./proj                              # head_op += 1
uv run python -m sement history ./proj                           # ops[] with metrics/providers
uv run python -m sement inspect ./proj                           # full manifest
uv run python -m sement capabilities                             # availability snapshot
```

**SD fill (`--provider sd-inpaint`):** `fill` takes `--prompt` (required,
non-empty for sd-inpaint), `--negative-prompt`, `--seed`, `--steps`, and
`--guidance` flags; unset values keep provider defaults (`negative_prompt`
"", `seed` 42, `steps` 20, `guidance` 7.5). MCP `preview_fill` takes the
same names as args (`provider=`, `prompt=`, `negative_prompt=`, `seed=`,
`steps=`, `guidance=`; aliases `sd`/`generative` resolve to `sd-inpaint`):

```fish
uv run python -m sement fill ./proj --region region-1 --provider sd-inpaint \
  --prompt "short black hair" --seed 42   # unavailable provider: E_PROVIDER_MISSING, nothing written
```

```python
preview_fill(ws, "proj", {"region_id": "region-1"},
             provider="sd-inpaint", prompt="short black hair", seed=42)
```

SD fill requires CUDA + `SEMENT_SD_INPAINT_MODEL`, refuses `pixel_art`
sources, and runs with the diffusers safety checker disabled (documented
deviation, failure-analysis F7). LaMa via CLI needs no prompt:
`SEMENT_LAMA_MODEL` (or `./models/lama.onnx`) + `--provider lama-onnx`.

Selectors: exactly one target — `--region ID` wins, else `--character`+`--label` must match exactly one region (`E_NO_TARGET`/`E_AMBIGUOUS`). Add `--confirm-low-confidence` to override the 0.45 gate. `--commit` on an op verb skips pending and commits immediately; `--preview [path]` controls preview PNG location (default `<project>/preview.png`).
