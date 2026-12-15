# Final report — sement PoC (2026-12-15)

**sement is a working proof-of-concept, not a complete product.** The
deterministic engine core, CLI, and MCP server are implemented and tested;
ML providers exist behind the registry with honest availability; a GUI does
not exist; ground-truth segmentation quality has not been measured. This
report (§19 structure) states exactly what was researched, built, measured,
and left undone. Evidence: [evaluation/results.md](evaluation/results.md),
[evaluation/failure-analysis.md](evaluation/failure-analysis.md),
[poc/results.md](poc/results.md).

## 1. Executive summary

- **Built:** offline-first, deterministic image-editing engine (Python 3.12,
  uv): manifest + CAS blob store, typed ops (recolour / warp / fill),
  plan→preview→commit lifecycle with undo/redo, engine-side compositing that
  guarantees outside-mask pixels byte-identical, CLI (JSON), and an MCP
  server (stdio, 15 tools).
- **Providers landed:** `manual`, `classical-telea`, `core-color`,
  `core-warp`, `lama-onnx` (Apache-2.0), `sd-inpaint` (CreativeML
  OpenRAIL-M, user-download-only), `grounding-sam` (Apache-2.0). The legacy
  `sd2-inpaint` stub was removed (`be2f992`); it is not a provider.
- **Measured:** E1 segmentation spike run (kill criterion not evaluable — no
  ground-truth masks); E2 generative spike **PASS** (19.07 s, 1259.6 MB
  inference peak vs 60 s kill line); synthetic benchmark 12/12 with
  outside-diff zero. Light test suite: **79 passed, 3 skipped** (env-gated
  real integrations). Generative-mode provider runs reported in
  [evaluation/results.md](evaluation/results.md).
- **Not built / not proven:** any GUI; multi-character `analyse`; calibrated
  confidence; ground-truth IoU on anime (the M-gate); real-image perfect-mask
  warp (E3 spike); a safety-filtering decision for `sd-inpaint`;
  prompt/seed flags on CLI `fill` or MCP `preview_fill`.

## 2. Research findings

| Question | Finding |
|---|---|
| Segmentation stack | No permissive-licence anime/animal part parser exists; stack = Grounding DINO tiny → SAM 2.1 small, parts synthesised from detector boxes, manual masks always available (ADR-0002). |
| E1 outcome | Chain works on photos (hair/face/clothing/person correct on both 1280px CC BY-SA photos) and fails small-part prompts on flat/pixel/3D synthetics (clothing→hair box, arm→whole figure). GDINO needs trailing-period prompts (`"person."` 0.925 vs `"person"` 0.044) — provider appends `.`. SAM `predicted_iou` 0.88–1.00 everywhere incl. wrong boxes: not correctness. |
| Generative fill | SD1.5-inpaint fits 6 GiB with sequential CPU offload (1260 MB inference peak) and is coherent-with-artifacts; E2 killed the "OOM/>60 s" hypothesis. LaMa ONNX is the licence-clean learned-erase tier (Apache-2.0, 92.6 MB). |
| Preservation | Model output outside the mask is never trustworthy (E2 raw mean diff 10.755); engine compositing, not the model, guarantees preservation. This invariant held in every measured run. |
| Licensing | Weights are never bundled or downloaded by the runtime (ADR-0001). Apache-2.0 models (GDINO/SAM2/LaMa) can ship-adjacent; OpenRAIL-M SD weights are user-download-only. |
| Runtime | Python 3.12 via uv (ADR-0003); torch 2.6.0+cu124; `torchvision==0.21.0` is a hard transformers Sam2 requirement (`db3eff8`). i7-6700 CPU-only ML paths are slow; manual box/mask is the CPU fallback. |

## 3. Implemented PoC

### 3.1 Architecture (as landed)

```
CLI (sement ...) ─┐
MCP stdio (15 tools) ─┴→ Engine: manifest + CAS store
                         ├─ plan → preview → commit / discard, undo/redo head pointer
                         ├─ compositing invariant (outside affected = byte-identical)
                         └─ provider registry (capabilities, missing_weights honesty)
                              ├─ manual (segment)        ├─ lama-onnx (inpaint, CPU ONNX)
                              ├─ classical-telea (fill)  ├─ sd-inpaint (generative, CUDA)
                              ├─ core-color / core-warp  └─ grounding-sam (GDINO→SAM2.1)
```

One GPU model resident at a time (detector unloads before segmenter);
providers load per call (latency cost, F12). No telemetry, no shell, no
runtime downloads anywhere in engine/CLI.

### 3.2 Features and verification

| Feature | Where | Verified by |
|---|---|---|
| init / inspect / history / capabilities | CLI + MCP | light suite (79 passed, 3 skipped) |
| manual mask import | CLI `import-masks`, MCP `import_manual_masks` | light suite |
| `analyse` auto-segmentation | CLI `analyse`, MCP `analyse`, engine | grounding-sam run 17 passed incl. real integration; photo smoke reproduced E1 exactly |
| recolour / warp / fill preview→commit | CLI verbs, MCP `preview_*`/`commit_preview` | light suite + benchmark 12/12 |
| lama-onnx fill | `--provider lama-onnx` (alias `lama`) | 18 passed with env / 17+1 skipped without |
| sd-inpaint fill | engine params `prompt`/`seed` (see §3.4 note) | 26 passed incl. real integration |
| undo / redo / export / save-reload | CLI + MCP | light suite |
| synthetic benchmark harness | `experiments/benchmark.py` | 12/12, repeat hashes matched |

### 3.3 Install and model acquisition

```fish
cd ~/Documents/sement
export PATH="$HOME/.local/bin:$PATH"
uv sync --extra dev            # core: numpy, Pillow, opencv-headless, pydantic, mcp==2.3.0, onnxruntime
uv sync --extra generative     # + torch==2.6.0, torchvision==0.21.0, transformers>=5.27.1, diffusers==0.43.0, accelerate>=1.16.0
uv run python -m sement capabilities
```

**Weights are never bundled and never downloaded by the runtime.**
Capabilities report `missing_weights` with an actionable reason until the
user points env vars at local snapshots:

| Provider | Env var | Source (user-downloaded) | Licence | Size | SHA-256 |
|---|---|---|---|---|---|
| grounding-sam (detector) | `SEMENT_GDINO_MODEL` | HF `IDEA-Research/grounding-dino-tiny` | Apache-2.0 | ~0.69 GB (ADR-0002) | not recorded in measured evidence |
| grounding-sam (segmenter) | `SEMENT_SAM2_MODEL` | HF `facebook/sam2.1-hiera-small` | Apache-2.0 | ~176 MB (ADR-0002) | not recorded in measured evidence |
| sd-inpaint | `SEMENT_SD_INPAINT_MODEL` | HF `stable-diffusion-v1-5/stable-diffusion-inpainting` (diffusers dir, `model_index.json`) | CreativeML OpenRAIL-M | not recorded in measured evidence | not recorded |
| lama-onnx | `SEMENT_LAMA_MODEL` (or `./models/lama.onnx`) | HF `opencv/inpainting_lama`, `inpainting_lama_2025jan.onnx` | Apache-2.0 | 92,591,623 bytes | `7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2` |

Orchestrator proof: with env vars set + generative extra, all of
manual / classical-telea / core-color / core-warp / lama-onnx / sd-inpaint /
grounding-sam report `available`.

### 3.4 Run / test / reproduce

```fish
# core flow (see poc/usage.md for full examples)
uv run python -m sement init ./proj ./source.png --kind photo
uv run python -m sement import-masks ./proj ./masks.json
uv run python -m sement analyse ./proj --labels 'hair,face,"upper clothing"'
uv run python -m sement recolour ./proj --label shirt --target "#ff0000"
uv run python -m sement fill ./proj --region region-1 --provider lama-onnx
uv run python -m sement commit ./proj --result <result_id>
uv run python -m sement export ./proj ./out.png

# NOTE on sd fill: prompt/seed are engine request params (params dict:
# prompt=..., seed=...; provider defaults seed 42). The CLI fill verb has
# --provider but no --prompt/--seed flags, and MCP preview_fill takes no
# provider/prompt/seed arguments (classical path) — SD fill today goes
# through the Python engine API. See poc/usage.md.

uv run pytest   # light env: 79 passed, 3 skipped (env-gated real lama/sd/grounding)

# spikes / harness (experiments/, outputs to caller-chosen dirs — never /tmp venvs)
uv run python experiments/e1_spike.py --samples <dir> --out <dir>
uv run python experiments/e2_spike.py --out <dir>            # --seed/--steps/--guidance available
uv run python experiments/benchmark.py --synthetic-demo --repeat-check --out <results.json>
uv run sement-mcp --workspace <dir>                          # MCP stdio server, 15 tools
```

### 3.5 Benchmark results (summary)

Full tables: [evaluation/results.md](evaluation/results.md). Headlines:
outside-diff **0 everywhere engine-composited**; E1 photo parts correct,
small-part prompts wrong by style; E2 PASS with artifacts; benchmark 12/12
synthetic (mechanics only, not semantic quality); LaMa outside max 0.

## 4. Implemented vs proposed (unambiguous)

| Item | Implemented | Proposed / not done |
|---|---|---|
| Engine core (manifest/CAS, ops, preview/commit, undo/redo) | ✅ | branching undo, blob GC |
| CLI verb set incl. `analyse`, `capabilities` | ✅ | `--prompt/--seed` on `fill` |
| MCP server, 15 tools, stdio | ✅ | provider/prompt/seed args on `preview_fill` |
| Providers behind registry | ✅ 7 ids (above) | OWLv2 detector / MobileSAM CPU fallbacks (ADR-0002, not landed) |
| Grounding-sam / lama-onnx / sd-inpaint weights handling | ✅ env-resolved, never downloaded | bundled weights (licence-barred for SD; not planned) |
| GUI | ❌ none | Gradio thin client → Tauri shell, later, as engine consumers |
| Segmentation quality evidence | eyeball + scores only | **GT-mask IoU study (M-gate)** — still owed |
| Multi-character analyse | ❌ single-character (F9) | character splitting |
| Warp on real images | synthetic/manual only | perfect-mask real-image E3 spike |
| SD safety filtering | ❌ disabled in provider (F7) | explicit filtering decision required |
| Performance | measured spikes/smokes | session caching under VRAM mutex; cold-load timing isolated |

## 5. Production recommendations

Keep: manifest + CAS store; engine-side compositing invariant; providers
behind the registry with `missing_weights` honesty; preview-before-commit;
manual-mask baseline (works with zero weights, CPU-only).

Change / add before production:

1. **Pin the ML churn surface.** `torch==2.6.0` + `torchvision==0.21.0` +
   `transformers>=5.27.1` + `diffusers==0.43.0` — transformers Sam2 hard-
   requires matching torchvision; treat upgrades as a tested unit, pin in lockfile.
2. **Run the GT anime IoU study (M-gate)** before any per-style ML claim;
   include oracle-box control and prompt/phrase sweep (research-gaps).
3. **Remove per-call reload**: session caching per provider under a VRAM
   mutex preserving the one-model-resident rule (fixes F12 latency and the
   SD 2156 MB load-peak inflation).
4. **Decide SD filtering explicitly** (F7): disabled checker is a product/
   legal decision to record, not a silent default.
5. **GUI later, as consumer**: Gradio thin client first, Tauri when editing
   UX needs it; edit semantics stay in the engine.
6. **Multi-character analyse + calibrated confidence** before auto-accepting
   regions (F9, F10).
7. **Isolated cold-load timings** (E2 download-conflated number must not be
   quoted; measure warm/cold separately) and CPU-latency table for i7-6700.
8. Ops rule from F8: venvs/weights never under `/tmp` tmpfs.

## 6. Repository status

### 6.1 Commit log (`git log --oneline`, newest first)

```
be2f992 fix: remove legacy sd2-inpaint stub (real provider is sd-inpaint)
db3eff8 fix: add torchvision==0.21.0 to generative extra (transformers Sam2 hard-requires it)
9069387 feat: GroundingDINO+SAM2 segment provider (analyse CLI/MCP, trailing-period prompts, honest missing_weights)
ec01044 feat: SD-inpaint generative provider (OpenRAIL user-download, pixel-art refused, optional extra)
0f341d6 exp: E1 segmentation spike (GDINO-tiny+SAM2.1-small smoke; box errors on flat/pixel parts, no GT IoU)
86d4d81 exp: E2 generative spike PASS (SD1.5-inpaint 19.1s, 1.26GB VRAM offload, OpenRAIL user-download)
4b64bdf feat: LaMa ONNX inpaint provider (Apache-2.0, env-resolved weights, real-run verified)
a4a2447 feat: synthetic benchmark harness (12/12 demo, outside-diff zero, repeat hashes)
69eee27 feat: MCP server (15 workspace-scoped tools, mcp==2.3.0, stdio smoke test)
461d637 docs: project/research/architecture/PoC/evaluation/production suites (44 md)
73434a3 feat: deterministic core engine (CAS store, typed ops, compositing invariant, CLI, 23 tests)
a72fda3 docs: editing/reconstruction, character representation, research gaps, bibliography
7c10f20 docs: stage-0 audit, licence matrix, segmentation research, ADR-0001..0003
```

### 6.2 Tests and dependencies

- Light env: **79 passed, 3 skipped** (env-gated real integrations).
  Generative-mode: grounding-sam 17 passed incl. real; sd-inpaint 26 passed
  incl. real; lama-onnx 18 passed with env / 17 passed + 1 skipped without.
- Core deps: numpy, Pillow, opencv-python-headless, pydantic>=2,
  `mcp==2.3.0`, `onnxruntime>=1.32.0`. Dev: pytest.
- Generative extra: `accelerate>=1.16.0`, `diffusers==0.43.0`,
  `torch==2.6.0`, `torchvision==0.21.0`, `transformers>=5.27.1`.

### 6.3 Model assets and licences

See table in §3.3 (GDINO/SAM2/LaMa Apache-2.0; SD OpenRAIL-M user-download-only;
LaMa SHA-256 recorded; other hashes/sizes not in measured evidence — flagged,
not invented).

### 6.4 Known issues (top blockers)

F1–F4 auto-mask quality by style, F6/F7 generative artifacts + disabled
safety checker, F9 single-character analyse, F10 uncalibrated confidence,
F11 no warp re-layering / no real-image E3, F12 per-call reload latency.
Detail: [evaluation/failure-analysis.md](evaluation/failure-analysis.md);
debt list: [production/technical-debt.md](production/technical-debt.md).

**Bottom line:** the PoC proves the deterministic engine + provider seams
and measures where ML quality holds (photos, E2-class fill) and where it
does not (small parts, pixel/3D auto-masking, unattended generation). It
does not prove segmentation IoU, multi-character analysis, real-image warp,
or any GUI experience. Those are the production entry criteria.
