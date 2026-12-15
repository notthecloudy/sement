# Benchmark design + harness status

**Harness implemented** (`experiments/benchmark.py`); synthetic demo run:
12/12 passed, outside-diff zero, repeat hashes matched — see [results.md](results.md).
Real-sample benchmark run (16–24 licence-clean images with reference masks) still pending; synthetic fixtures test mechanics/pixel preservation only, not semantic quality.

## Principles

- **Success ≠ single score.** Report per-style, per-op metric vectors + human eyeball verdicts. No composite pass mark across categories.
- **Hard gate first:** preservation invariant is pass/fail per op before any quality metric is read.
- **Degraded honesty checked:** classical fill must report `degraded=True`; warp holes must appear in uncertainty mask. A "good-looking" result with wrong flags is a failure.

## Sample plan: 16–24 images

| Slice | Count | Notes |
|---|---|---|
| photo | 4–6 | single + multi character; garment recolour, limb warp, erase |
| anime | 4–6 | E1 kill criteria lives here; hair/clothes/face regions |
| render (3D) | 3–5 | clean edges; warp suitability stress |
| pixel_art | 3–5 | native res, small grids; nearest/feather-0 rule check |
| Edge cases | included above | occluded accessory, creature/animal part, empty/tiny mask (must refuse), mask >95% (must refuse), stale region (must refuse), low-confidence region (gate) |

Each sample: source image + reference masks (at least for E1 IoU) + planned ops. Provenance per [datasets-and-provenance.md](datasets-and-provenance.md).

## Metrics collected per run

Outside-diff (hard gate), inside coverage, colour |ΔL| + target distance, warp displacement error + hole count, wall time, peak VRAM/RAM. Definitions/threshold status: [metrics.md](metrics.md). E-gates: E1 run (kill criterion not evaluable — no GT masks), E2 PASS, E3 synthetic-only (real-image spike pending); numbers in [results.md](results.md).

## Procedure sketch

1. Init project (`--kind` per slice), import reference masks, record manifest hash.
2. Run demo ops a/b/c per sample via CLI; capture JSON outputs + preview PNGs + metrics.
3. Assert hard gates programmatically; eyeball previews per style; log failures verbatim (no cherry-picking).
4. Record cost (time/VRAM/RAM) per op; sequential-load rule enforced for ML runs.

## Reproduce (synthetic demo)

```fish
uv run python experiments/benchmark.py --synthetic-demo --repeat-check --out <results.json>
# demo output was /tmp/opencode/benchmark-demo/results.json (not committed): 12/12, wall 0.006–0.095s
```
