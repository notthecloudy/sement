# Model orchestration

## Registry (`registry.py`)

Static code-defined table `PROVIDERS: list[ProviderInfo]`. `capabilities()` returns a copy — pure/local, downloads nothing, loads no models. `capabilities_dict()` serialises for CLI/MCP. Fields per entry: `id, kind, version, licence_spdx, vram_estimate_mb, status, reason`.

Current output of `sement capabilities` (verified):

| id | kind | version | licence_spdx | vram | status |
|---|---|---|---|---|---|
| manual | segment | 1 | Apache-2.0 | 0 | available |
| classical-telea | inpaint | 1 | Apache-2.0 | 0 | available |
| core-color | color | 1 | Apache-2.0 | 0 | available |
| core-warp | warp | 1 | Apache-2.0 | 0 | available |
| grounding-sam | segment | 0 | Apache-2.0 | 0 | missing_weights |
| sd2-inpaint | inpaint | 0 | OpenRAIL-M | 0 | missing_weights |

`missing_weights` reasons state ML providers are out of scope for the deterministic core. `vram_estimate_mb=0` on placeholders means unmeasured, not zero-cost.

## missing_weights honesty

- `get_provider(id)` returns `None` for unavailable/unknown; also returns `None` for `core-color`/`core-warp` (engine-internal ops called directly, listed in registry for capability visibility only).
- `build_plan` refuses unavailable or kind-mismatched providers with `E_PROVIDER_MISSING` + registry reason. No silent substitution, no fake success, no download attempt anywhere in engine/CLI.

## Fallback reality (code vs plan)

**There is no `allows_fallback` field or fallback logic in landed code** (grep: zero hits in `src/`). Fallback today = explicit `provider_id` choice by caller + per-op defaults (`DEFAULT_PROVIDER`). Any future fallback semantics (e.g. GDINO→OWLv2, SAM→MobileSAM per ADR-0002 "kept as fallback") must add the flag/mechanism to registry+engine first; docs must not claim it exists. Planned rule when it lands: fallback only if provider entry/record explicitly allows it, and the `actual_provider`/`providers_used` on the result/op record must name what really ran (fields already exist on `Result`/`OpRecord`).

## Sequential load (planned ML)

One GPU model resident at a time on 6 GiB VRAM; unload detector before segmenter before inpainter. Enforcement lands with ML providers (pending-E1/E2); registry `vram_estimate_mb` becomes measured values then.
