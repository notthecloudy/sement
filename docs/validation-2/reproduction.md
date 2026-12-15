# Reproduction — environment, commands, and `/tmp` artifacts (Validation 2)

Everything numerical in the sibling docs traces to the JSONs below. This file records the measured environment, the exact command per artifact, what lives only under `/tmp` (and how to reacquire it), and determinism notes. No model experiments were run for this documentation pass; commands are transcribed from the committed scripts' own usage headers and `argparse` definitions.

## Environment (measured)

| Item | Value | Source |
|---|---|---|
| OS / kernel | Arch Linux, `7.3.7-2-cachyos-eac` x86_64 | `uname` at doc time |
| CPU | Intel Core i7-6700 @ 3.40 GHz | `/proc/cpuinfo` |
| RAM | 31 GiB | `free` |
| GPU | NVIDIA GeForce RTX 3050, 6144 MiB, driver 620.85.02 | `nvidia-smi` |
| Python | 3.12.16 (uv-managed; `.venv` light env) | JSON headers + venv check |
| Torch | 2.6.0+cu124, CUDA 12.4 | segmentation.json header; safety results.json |
| Transformers | 5.27.1 | segmentation.json header (`>=5.27.1` pin in pyproject) |
| Torchvision | 0.21.0 | pyproject generative extra pin |
| Diffusers | 0.43.0 | pyproject generative extra pin |
| ONNXRuntime | 1.32.0 | structural.json header; light venv check |
| NumPy | 2.5.5 | structural.json header; light venv check |
| OpenCV | 5.1.0 (cv2) | structural.json header; light venv check |

Branch: `validation-2`. Lane commit heads: segmentation `5e3b39c`, structural `5e3b39c`, confidence `853321d`. See [report.md](report.md) for the full commit list.

## Commands per artifact

### 1. Programmatic dataset

```fish
.venv/bin/python validation/gen_programmatic.py [--skip-blender] [--keep-work] [--blender <path>]
```

Writes `validation/data/programmatic/<id>/` (image, clean plate, masks) and `validation/manifests/programmatic.json`. Blender lane renders material-override + silhouette + solo amodal passes (`--skip-blender` regenerates pixel/flat lanes only). Seeded/deterministic.

### 2. External acquisition (COCO + Commons + LIP probe)

```fish
.venv/bin/python validation/acquire_external.py \
  --out /tmp/opencode/val2-ext \
  --coco-count 12 \
  [--skip-commons] [--skip-lip] \
  [--manifest validation/manifests/external.json]
```

Downloads go to `/tmp` only (default out dir). COCO: tries the per-file annotations URL first, falls back to the official annotations zip (`curl -k` after cert failure — see script header), validates JSON structure, records sha256 per file. Selection rule is deterministic (documented in the script header and [dataset.md](dataset.md)). LIP is a reachability probe only (`--skip-lip` to skip); no LIP data is retained in the manifest.

### 3. Segmentation eval

```fish
SEMENT_GDINO_MODEL=<snapshot-dir> SEMENT_SAM2_MODEL=<snapshot-dir> \
.venv/bin/python validation/eval_segmentation.py \
  [--threshold 0.25] \
  [--out validation/results/segmentation.json] \
  [--coco-overlay-dir /tmp/opencode/val2-eval/overlays] \
  [--entry-ids <comma-list>] [--skip-oracle]
```

Model discovery: env vars `SEMENT_GDINO_MODEL` / `SEMENT_SAM2_MODEL` if set, else the single snapshot under `/tmp/opencode/hf/hub/models--*/snapshots/*/config.json`. Fails clearly if absent — the runtime/eval never downloads weights (`local_files_only`). COCO overlays go to `/tmp/opencode/val2-eval/overlays/` (never committed); programmatic overlays are committed under `validation/results/overlays/`. `--skip-oracle` is debug-only.

### 4. Structural benchmark (light venv)

```fish
SEMENT_LAMA_MODEL=/tmp/opencode/lama/inpainting_lama_2025jan.onnx \
.venv/bin/python validation/structural_benchmark.py
```

Writes `validation/results/structural.json` and `validation/results/structural/S*_after.png` / `S*_diff.png`; temp projects under `/tmp/opencode/val2-structural/<case>/`. LaMa path defaults via `os.environ.setdefault` to the `/tmp/opencode/lama/` location. Runs in the light `.venv` (numpy/cv2/onnxruntime; no torch needed). PHOTO case reads `/tmp/opencode/e1samples/photo_man.jpg` if present and otherwise records the same skip.

### 5. Confidence analysis

```fish
.venv/bin/python validation/confidence_analysis.py
```

Reads `validation/results/segmentation.json`, writes `validation/results/confidence.json`. Analysis only — no engine/src changes, no models. Output has no timestamp, sorted keys, 6-decimal floats.

### 6. SD safety experiment

```fish
/tmp/opencode/e2venv/bin/python validation/safety_experiment.py \
  [--model-dir <snapshot>] [--out-dir /tmp/opencode/val2-safety] [--steps 20]
```

**Environment note:** this script must run under the E2 venv (`/tmp/opencode/e2venv`) or an equivalent generative-extra environment — it needs torch/diffusers/CUDA; the light `.venv` is insufficient. Loads the local snapshot only, never downloads (fails if `/tmp/opencode/e2hf/` snapshot absent). Reads E1-era inputs from `/tmp/opencode/e2out/` (C1). Writes PNGs + `results.json` to the out dir. The shipped provider policy tests are model-free:

```fish
.venv/bin/python -m pytest tests/test_sd_safety.py
```

## Artifacts that live only under `/tmp`

None of the following are in the repo. They are reacquirable via the pointers given; the repo holds scripts, manifests, provenance (sha256), and results JSONs only.

| Artifact | Path | Reacquire via |
|---|---|---|
| HF snapshots (GDINO, SAM2) | `/tmp/opencode/hf/hub/models--*/snapshots/` | Re-download snapshots from HF (`IDEA-Research/grounding-dino-tiny`, `facebook/sam2.1-hiera-small`) into the hub layout, or point `SEMENT_GDINO_MODEL` / `SEMENT_SAM2_MODEL` at any local snapshot dirs |
| SD1.5-inpaint snapshot | `/tmp/opencode/e2hf/hub/models--stable-diffusion-v1-5--stable-diffusion-inpainting/snapshots/` | Re-download `stable-diffusion-v1-5/stable-diffusion-inpainting` (diffusers layout) into that hub layout, or pass `--model-dir` |
| LaMa ONNX | `/tmp/opencode/lama/inpainting_lama_2025jan.onnx` | Re-download from HF `opencv/inpainting_lama`; expected sha256 `7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2` (verify before use) |
| COCO images + rasterized masks | `/tmp/opencode/val2-ext/coco/` | Rerun `acquire_external.py` (deterministic selection; per-entry sha256 in external.json verifies integrity) |
| Commons images | `/tmp/opencode/val2-ext/commons/` | Rerun `acquire_external.py` (per-entry `source_url` + sha256 in external.json) |
| COCO eval overlays | `/tmp/opencode/val2-eval/overlays/` | Rerun `eval_segmentation.py` |
| Safety experiment outputs | `/tmp/opencode/val2-safety/` | Rerun `safety_experiment.py` under e2venv (inputs C1 from `/tmp/opencode/e2out/`) |
| Structural temp projects | `/tmp/opencode/val2-structural/` | Created by `structural_benchmark.py` on each run |
| E2 venv | `/tmp/opencode/e2venv/` | Recreate per Phase 1 E2 instructions (generative extra); note F8 quota warning below |

## `/tmp` quota warning (Phase 1 F8)

`/tmp` here is a quota-limited tmpfs. Phase 1 hit the quota twice mid-download when venvs/weights (~12G trees) were placed under `/tmp`. Standing rule: **never place venvs or multi-GB weight trees under `/tmp`** for new work — relocate to disk (e.g. `~/.cache`) with symlinks back if a script hardcodes a `/tmp` path. Timing measured across a failed/restarted download is invalid and must not be quoted (F8/F12).

## Determinism notes

- **Confidence:** no timestamp in output; rerunning on the same `segmentation.json` yields byte-identical `confidence.json` (sha256 `a9d9e197…` observed; header records `git_head 853321d` and input sha256 `eedf176e…`). One caveat in the script header: identical bytes assume the git HEAD is unchanged between runs (key ordering is sorted; the recorded HEAD string is the only run-dependent field).
- **Structural:** S10 rerun of S1 in a fresh project produced an identical output sha256 (`e36a1126…`, `sha256_match_s1: true`). Warp path is deterministic.
- **Segmentation eval:** single run — no rerun determinism claim is made for model outputs. Load probes (GDINO 3.417s, SAM2 0.292s) and per-image wall/VRAM numbers are from that one run. The JSON header records model snapshot basenames + config sha256s for pinpointing what ran.
- **Safety experiment:** single seed (42) run; on/off pairs are pixel-identical where unflagged, which is the determinism evidence available. No multi-seed claim.
- **Programmatic dataset:** seeded generator; regeneration is deterministic by construction (Blender lane depends on local Blender build — `--blender` path recorded in script defaults; pixel/flat lanes are pure numpy/PIL).

## What is committed (reproducibility floor)

Scripts (`validation/*.py`), both manifests + `external-report.md`, all three results JSONs, programmatic data + overlays + structural visuals, and these docs. A reproducer with a GPU, the generative extra, and reacquired `/tmp` artifacts can regenerate every number; a reproducer without weights can still regenerate `confidence.json` from the committed `segmentation.json` and verify the structural/dataset artifacts.
