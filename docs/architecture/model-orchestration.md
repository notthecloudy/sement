# Model orchestration

## Registry (`registry.py`)

Static code-defined table `PROVIDERS: list[ProviderInfo]`. `capabilities()` returns a copy — pure/local, downloads nothing, loads no models. `capabilities_dict()` serialises for CLI/MCP. Fields per entry: `id, kind, version, licence_spdx, vram_estimate_mb, status, reason`.

Final provider table (as landed; statuses are computed fresh per call from env/deps):

| id | kind | licence_spdx | env var | vram_estimate_mb | status semantics |
|---|---|---|---|---|---|
| manual | segment | Apache-2.0 | — | 0 | always `available` (zero weights, CPU) |
| classical-telea | inpaint | Apache-2.0 | — | 0 | always `available`; result always `degraded` |
| core-color | color | Apache-2.0 | — | 0 | `available` (engine-internal op; `get_provider` returns None by design) |
| core-warp | warp | Apache-2.0 | — | 0 | `available` (engine-internal op) |
| lama-onnx | inpaint | Apache-2.0 | `SEMENT_LAMA_MODEL` (or `./models/lama.onnx`) | 0 (CPU ONNX) | `missing_weights` if file absent; `unavailable` if onnxruntime missing; else `available` |
| sd-inpaint | inpaint | CreativeML-OpenRAIL-M | `SEMENT_SD_INPAINT_MODEL` | 1300 | `missing_weights` if no diffusers dir/`model_index.json`; `unavailable` if torch/diffusers missing or CUDA absent; else `available` |
| grounding-sam | segment | Apache-2.0 | `SEMENT_GDINO_MODEL` + `SEMENT_SAM2_MODEL` | 1100 | `missing_weights` if either snapshot/`config.json` absent; `unavailable` if torch/transformers/torchvision missing; else `available` |

Aliases canonicalised at the registry boundary: `lama`, `classical`, `sd`,
`generative`, `sd15-inpaint`.

**Removed provider:** legacy `sd2-inpaint` stub was deleted in `be2f992` —
it must not appear in any table, registry output, or doc as a provider. The
real generative provider is `sd-inpaint`.

With env vars set + generative extra installed, all seven ids report
`available` (orchestrator-verified). VRAM estimates are measured peaks
rounded up (GDINO-stage 1055 MB, SD inference 1260 MB); `0` on CPU providers
means no GPU residency, not "free".

## missing_weights honesty

- `get_provider(id)` returns `None` for unavailable/unknown; also returns `None` for `core-color`/`core-warp` (engine-internal ops called directly, listed in registry for capability visibility only).
- `build_plan` refuses unavailable or kind-mismatched providers with `E_PROVIDER_MISSING` + registry reason. No silent substitution, no fake success, no download attempt anywhere in engine/CLI.

## Fallback reality (code vs plan)

**There is no `allows_fallback` field or fallback logic in landed code** (grep: zero hits in `src/`). Fallback today = explicit `provider_id` choice by caller + per-op defaults (`DEFAULT_PROVIDER`). Any future fallback semantics (e.g. GDINO→OWLv2, SAM→MobileSAM per ADR-0002 "kept as fallback") must add the flag/mechanism to registry+engine first; docs must not claim it exists. Planned rule when it lands: fallback only if provider entry/record explicitly allows it, and the `actual_provider`/`providers_used` on the result/op record must name what really ran (fields already exist on `Result`/`OpRecord`).

## Sequential load (landed behaviour)

One GPU model resident at a time on 6 GiB VRAM: grounding-sam runs GDINO for
all prompts, releases it (`del` + `cuda.empty_cache()`), then loads SAM2.1;
sd-inpaint uses `sequential_cpu_offload` and releases the pipeline after the
call (`del` + empty cache). Registry `vram_estimate_mb` now carries measured
values (1100 / 1300). Known cost: providers load per call — no session cache —
and sd-inpaint's `.to("cuda")` before offload inflates measured peak to
2156 MB over load+inference (E2 inference-only peak 1260 MB). Session caching
under a VRAM mutex is the recorded production fix (failure-analysis F12).
