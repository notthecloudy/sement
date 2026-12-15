# ADR-0008: Desktop shell — Tauri 2.x + Python sidecar, conditional on spike gate; Electron fallback

- Status: **Accepted-conditional** (condition = spike gate below; until it passes, no shell beyond a throwaway prototype is built on this decision)
- Date: 2026-12-15
- Amends/supplements: ADR-0001 (Apache-2.0 distribution), ADR-0003 (Python-first engine)

## Context

The PoC has no GUI. Production needs a desktop editor whose hard part is a **16 MP tiled canvas** (pan/zoom, pen stroke capture, mask/preview compositing) driving a Python engine that must stay the single implementation of edit semantics. Constraints, in priority order:

1. Licence compatibility with Apache-2.0 distribution (ADR-0001) — no copyleft traps, no custom-licence pollution.
2. Canvas/pen performance, **demonstrated per platform webview**, not claimed from framework marketing.
3. Offline install and sane bundle size; signed binaries.
4. A fallback path that does not rewrite the frontend or engine if the primary shell fails its gate.

## Decision

1. **Primary shell: Tauri 2.x, pinned stable** (explicitly *not* 3.0 alpha). Rust code is **supervisor only**: spawn/supervise the sidecar, native dialogs, window management. No editing logic in Rust.
2. **Frontend: TypeScript + WebGL2 tiled canvas** — 512 px tiles, pyramid + LRU, one composite shader, masks composited client-side, strokes committed on pointer-up as vector payloads (no pixels/base64 per stroke). Details: [desktop-application.md](../production/architecture/desktop-application.md).
3. **Engine process: PyInstaller-packaged Python sidecar**, separate entrypoint from the MCP server, speaking stdio newline JSON-RPC 2.0 with progress/cancel by request id. Pixels travel as CAS/files. Startup handshake `{engine_version, schema_version, protocol_version}` — any mismatch **refuses start**.
4. **Spike gate (pre-condition).** Before building beyond a prototype, demonstrate on each target webview (WKWebView, WebKitGTK, WebView2): tiled 16 MP pan/zoom at **60 fps**; pen pressure + coalesced events; acceptable sidecar round-trip (tile fetch, stroke commit). Results committed as JSON (testing doc §4).
5. **Fallback: Electron, shell-only.** If the gate fails, swap the shell for Electron keeping the TypeScript frontend and the sidecar protocol **unchanged**. The spike is therefore run so that its failure mode is cheap.
6. **Bundle:** base ships manual/classical/colour/warp/LaMa only. torch/GDINO/SAM/SD are optional downloadable extras behind the signed, hash-verified provider-manager install flow (honest `missing_weights` otherwise). Sidecar and shell binaries are signed/notarized.
7. **Windows WebView2:** the evergreen bootstrapper requires network and breaks offline install. Decision: ship the **offline installer payload (~127 MB)** in the installer, or hard-require preinstalled WebView2 with an honest install-time failure. No silent network fetch. (Final sub-choice recorded at M2 packaging, with measured installer size.)

## Alternatives considered

| Alternative | Licence | Why rejected |
|---|---|---|
| Electron (primary) | MIT | >100 MB claimed Chromium; monthly Chromium-version treadmill toil. Perfectly serviceable — hence the designated fallback, where its consistency is an asset and its weight is already paid. |
| Qt / PySide | LGPL-3.0-only (mostly) + **GPL-only module traps** | Best native pen support in the field, but LGPLv3 compliance overhead plus GPL module minefield is a poor fit for Apache-2.0 distribution; in-process coupling (crash/GIL) with the Python engine fights the supervisor/sidecar split. |
| Flutter | BSD-3-Clause | Canvas/pen story weaker than WebGL2-on-webview for tiled compositing; second toolkit to staff. |
| egui | Apache-2.0/MIT | Immediate-mode widgets; tiled GPU canvas + accessibility would be hand-built; no webview reuse under fallback. |
| Slint | **Custom royalty-free / GPL / commercial** | Custom licence pollutes the Apache-2.0 story (ADR-0001) — rejected on licence alone. |
| iced | MIT | Elm-style widget tree; DIY canvas cost as egui, without the webview fallback path. |
| Avalonia | MIT (mostly) | Second runtime (.NET) in the bundle; canvas story no better than the webview path. |

Full evaluation: [technology-evaluation.md](../production/architecture/technology-evaluation.md) §1.

## Consequences

- Two moving parts to package and sign (shell + PyInstaller sidecar) instead of one binary — accepted; the sidecar boundary is what makes the Electron fallback and future provider-process isolation cheap.
- Webview variance (especially WebKitGTK) is the central risk — retired by the spike gate before real investment, per webview, with committed numbers.
- The frontend must never assume Tauri APIs beyond the supervisor contract (file dialogs, spawn, notifications) so the Electron swap is a wrapper change, not a frontend rewrite. Enforced by keeping all engine traffic on the JSON-RPC sidecar protocol.
- Tauri 2.x pinning means shell upgrades follow the same tested-unit discipline as the torch stack.

## Evidence

- No GUI exists yet; shell performance claims are **Not demonstrated** until the spike runs. This ADR explicitly conditions adoption on that evidence.
- Licence texts for Tauri (MIT-or-Apache-2.0; project takes the Apache leg), Electron (MIT), Qt (LGPL-3.0/GPL modules), Slint (custom), Flutter (BSD-3), egui (Apache/MIT), iced (MIT) verified in the production technology evaluation.
- Manual-first editing path the shell must expose is **Demonstrated** (Validation 2); automatic localisation it must *not* oversell is **Experimental** (39.9%).

## Revisit when

- Spike gate fails on any target webview ⇒ Electron fallback activates (this ADR's own fallback clause, not a new decision).
- Tauri 3.x reaches stable with the spike re-run green, or a webview platform is dropped/added.
- A native shell (Qt-class pen quality) becomes licence-clean for Apache-2.0 distribution, or measured pen latency on webviews proves unacceptable in real use despite passing the spike.
- Distribution model changes (e.g. store-only shipping with mandated runtimes).
