# Testing and benchmarking — layers, gates, and budgets

Principle carried from Validation 2: **numbers come from committed JSONs or they don't exist.** Where a lane summary and a committed result file disagree, the file wins. Every production claim in the architecture docs is tagged Demonstrated / Limited / Experimental / Not demonstrated against this evidence discipline.

## 1. Test layers

| Layer | Content | Notes |
|---|---|---|
| Unit — ops | Colour/warp/classical-fill maths on synthetic arrays; boundary cases (extreme scale refusal, empty mask) | Fade-in from PoC suites (`test_color`, `test_warp`, `test_composite`) |
| Unit — providers (fake injection) | Registry availability honesty (`missing_weights`), prompt mapping (trailing-period), safety-flag blocking, pixel-art refusal — with fakes, no weights needed | Real-integration provider tests stay env-gated, as in PoC |
| Engine transactions | plan→preview→commit/discard, undo/redo, commit-after-undo truncation naming, stale-plan refusal, degraded-commit block (M0), off-canvas refusal `E_OFF_CANVAS` | Contract: preview never mutates head state |
| Crash injection | Kill/fail at each write-order step (blob write, DB commit, snapshot regen; pending-preview write); restart must expose old-head **or** new-head, never torn state; corrupt pending record must not silently become `{}` | New in M0 with Docs-B storage |
| Preservation property tests | Outside-affected pixels byte-identical for **every** op type and provider, incl. adversarial masks (touching border, 95% area, feather overlap); outside-diff is computed, and explicit-unavailable is a tested state | The invariant held in every measured run to date; production keeps it as a hard gate, not a metric |
| Golden parity (conditional) | If a Rust/PyO3 accelerator is ever added: byte-equal outputs vs numpy path on the golden corpus before swap-in | No accelerator scheduled (ADR-0003 trigger) |
| MCP contract tests | All tools vs pinned `mcp==2.3.0`: schema shapes, error codes, workspace-escape refusals (`..`, absolute, symlink), structured-output bounds, no stack-trace leakage | SDK bump = re-run this suite first |
| Desktop spike tests | §4: 16 MP tiled pan/zoom frame-time, pen pressure/coalesced-event delivery, sidecar round-trip latency | Gate for ADR-0008, per webview |
| Packaging smoke | Clean-machine install per OS (Linux/macOS/Windows): offline install, first-run honest capabilities, base-bundle manual→recolour→fill→export flow with zero downloads, sidecar handshake refusal on version mismatch | Required exit evidence for M2 |

Existing suite carried forward: the PoC/Validation-2 tests (store, composite, colour, warp, engine-history, preservation-export, CLI, MCP, lama/sd/safety/grounding env-gated integrations, benchmark invariants). 111 cases collected on this branch at carry-over, of which the real-model integrations stay env-gated — skipped-but-visible without weights, never silently dropped.

## 2. Segmentation GT benchmark harness (carried forward)

Validation 2 built the harness; production keeps it as the localisation gate, with its discipline intact:

- **Committed source of truth:** `validation/results/segmentation.json` (28 GT images, 143 label rows) + manifests (16 programmatic committed, 12 COCO local-only). The 9 Commons images without human masks stay **excluded from every metric** until annotated.
- **Dev/eval split discipline:** tuning (prompts, thresholds, pairing heuristics) happens on the dev split; the eval split is run once per candidate claim. No threshold is fit on eval and then reported on eval.
- **Oracle control mandatory:** every pipeline number is reported beside the GT-box oracle (Validation 2: pipeline median IoU 0.287 vs oracle 0.936 cleaned / 0.860 raw) so "detector vs segmenter" attribution stays honest.
- **Per-stratum reporting:** style (photo/anime/pixel/3D/flat) × label-family (incl. left/right separately). Headline-only reporting is rejected — `arm_left` 1/14 hides inside any aggregate.
- **Structural plate-scored cases:** S1–S10 + PHOTO carried forward as the warp/fill plate set (outside-expanded-diff, endpoint error, hole/vacated MAE). PHOTO stays `skipped_no_gt_mask` until a human mask exists; predictions are never promoted to GT.

## 3. Confidence calibration protocol

Validation 2 verdict: detection score Brier 0.2416 vs base-rate 0.2397, AUC 0.635; SAM `pred_iou` rejected as a correctness signal; **no dev threshold reaches precision ≥ 0.90 at coverage ≥ 0.10**. Autonomous proceed is **Not demonstrated**.

Production protocol before any confidence band/threshold is claimed:

1. **Larger, stratified n** — sized per stratum (style × label family), reported with coverage. n=143 total was enough to reject calibration, not to fit one.
2. Fit thresholds on **dev**, evaluate once on **eval**; report Brier, AUC, calibration curve, and precision-at-coverage together.
3. Acceptance bar to even propose a band: precision ≥ 0.90 at coverage ≥ 0.10 **on eval**, per stratum claimed.
4. Until then: scores shown separately and labelled (detector match vs mask-fit; `label == detection` stated), no traffic lights, no sorting, no auto-select, no auto-accept. The PoC's single `CONFIDENCE_GATE = 0.45` plan-time refusal is **removed/replaced** — an uncalibrated gate that blocks manual-first work is worse than none (see migration doc).

## 4. Performance budgets (summary; arithmetic in performance doc)

Budgets are split **load vs inference** — the Phase-1 E2 headline conflated download+load with inference and must not be quoted that way again.

| Budget | Target / measured |
|---|---|
| Canvas pan/zoom (16 MP, tiled) | 60 fps — **spike gate**, not yet demonstrated |
| Analyse repeat calls (session-resident GDINO) | No GDINO reload when resident (session cache) |
| Peak VRAM envelope (6 GB card) | **≤ 6 GB** total; measured stage peaks: GDINO ~1055 MB, SAM ~293 MB, SD inference 1260 MB (load+infer 2156 MB is the per-call-reload artefact session caching removes) |
| SD inpaint time budget | E2 PASS line stands: ≤ 60 s, measured 19.07 s inference-class run |
| Cold load | Measured and reported separately per provider (F12), never merged into inference numbers |

## 5. Benchmark evidence rules

- Results land as committed JSON under `validation/results/` (or successor dir) with manifest + command + environment (reproduction.md pattern).
- Safety experiments that produced `/tmp` artefacts in Validation 2 must land committed outputs in production runs — uncommitted numbers are anecdotes.
- Repeatability: benchmark harness re-run hashes must match (PoC `experiments/benchmark.py --repeat-check` pattern retained).
- Any number quoted in architecture docs carries its stratum and n. "Works" without scope is not a claim this project makes.
