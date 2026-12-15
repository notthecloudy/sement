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

## Fill / undo / redo / history / discard

```fish
uv run python -m sement fill ./proj --region region-1            # degraded: true (Telea)
uv run python -m sement discard ./proj --result <result_id>      # drops pending + unreferenced blobs
uv run python -m sement undo ./proj                              # head_op -= 1
uv run python -m sement redo ./proj                              # head_op += 1
uv run python -m sement history ./proj                           # ops[] with metrics/providers
uv run python -m sement inspect ./proj                           # full manifest
uv run python -m sement capabilities                             # availability snapshot
```

Selectors: exactly one target — `--region ID` wins, else `--character`+`--label` must match exactly one region (`E_NO_TARGET`/`E_AMBIGUOUS`). Add `--confirm-low-confidence` to override the 0.45 gate. `--commit` on an op verb skips pending and commits immediately; `--preview [path]` controls preview PNG location (default `<project>/preview.png`).
