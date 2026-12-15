# Desktop application — Tauri shell, WebGL2 tiled canvas, Python sidecar

Status: **decision made, implementation gated**. Shell choice is conditional on the spike gate in [ADR-0008](../../decisions/ADR-0008-desktop-shell-tauri-sidecar.md). Evidence tags in this document: **Demonstrated** = measured in Phase 1 / Validation 2; **Limited** = works within measured limits; **Experimental** = mechanism exists, evidence insufficient; **Not demonstrated** = do not claim. Source gate: [validation-2/report.md](../../validation-2/report.md).

## 1. Shape

```
Tauri 2.x shell (Rust, supervisor only)          ships signed/notarized
 ├─ WebView: TypeScript + WebGL2 tiled canvas    (WKWebView / WebKitGTK / WebView2)
 └─ spawns + supervises ── sidecar (PyInstaller Python)
        stdio, newline-delimited JSON-RPC 2.0
        → Engine facade → providers / CAS / project.db
```

- **Rust side is supervisor only.** It spawns the sidecar, forwards stdio, opens native file dialogs, manages window/tray/updater hooks. It contains no editing logic, no pixel handling beyond passing file paths and tile requests through.
- **Python sidecar is the engine process.** Same `Engine` facade the CLI and MCP server call (see [mcp-and-sdk.md](mcp-and-sdk.md)). It is a **separate entrypoint** from the MCP server — the desktop protocol is not MCP, so the studio transport can evolve without touching the public MCP contract.
- **Pixels move as CAS/files, never inline.** Preview results, masks, tiles, and exports are files (CAS blobs or workspace files). JSON-RPC carries ids, hashes, paths, rectangles, and scalars only. A 16 MP image is ~48 MB raw; base64-inlining it per response is forbidden by design.
- **Protocol.** Newline-delimited JSON-RPC 2.0 over stdio. Every long-running request gets progress notifications and cancellation keyed by request id. At startup the sidecar must return a health handshake:

  ```json
  {"engine_version": "…", "schema_version": 2, "protocol_version": 1}
  ```

  Any mismatch against the shell's expected triple **refuses start** with a plain-language reason. No silent downgrade, no best-effort continue.

### Why the frontend is TypeScript + WebGL2, not something else

The canvas must composite a 16 MP source plus mask/preview overlays at interactive rates while the user pans, zooms, and draws. That is a GPU compositing problem, not a widget problem:

- **512 px tiles with a pyramid + LRU cache.** Tiles are fetched on demand from the sidecar (file/CAS backed), evicted least-recently-used. Zoom levels use the pyramid; only visible tiles at the needed level are resident.
- **One composite shader.** Source tile + accepted-mask overlay + proposal overlay + preview/affected overlay are composited in a single fragment shader pass. Mask display stays **client-side** (the mask is a texture, not a re-rendered image per stroke).
- **Commit on pointer-up.** Stroke geometry (polyline points, brush radius, pressure samples, coalesced events) is accumulated client-side and sent once on pointer-up as a compact vector/polygon payload. **No pixels, no base64, no per-move-event RPC.** The engine applies the stroke as an in-engine mask op (R9, below) and returns a new mask blob id.
- **Pen input.** Pointer Events with `getCoalescedEvents()` and pressure are required. This is exactly what the spike gate measures on each platform WebView (see §7).

## 2. Layout (designer spec, condensed)

- **Centre:** canvas (WebGL2 tiled).
- **Left toolbar:** Hand, Region-pick, Brush, Eraser, Polygon, Lasso, Point prompt, Box prompt, warp handles.
- **Right tabs:** Regions / Properties / Providers.
- **Bottom:** History drawer + pending-preview strip. The preview strip is the **single commit point**: one preview visible at a time, commit/discard there, nowhere else.
- **Top bar:** project name, agent-presence pill, provider pill.
- **Status bar:** preservation check result (outside-affected diff), offline badge.

Minimum working width **900 px**; below that the layout degrades to stacked panels rather than shrinking the canvas below usability. Desktop-first; no mobile layout is promised.

## 3. Manual-first interaction rules (binding on the UI)

1. **Proposals ≠ accepted.** Automatic `analyse` output renders **dashed, distinct** from accepted regions (solid). A proposal affects nothing until the user accepts it.
2. **Per-region choices.** Every proposal offers: **Use as-is** (accept verbatim), **Fix** (enter mask correction, then accept), **Not this part** (reject, with reason recorded).
3. **Scores labelled separately, never merged.** Detector match score and mask-fit score are shown as two labelled numbers. Where label confidence equals the detection score by construction, the UI states **"label == detection"** — this is measured fact (`grounding_sam.py:446`, Validation 2 confidence lane), not a UI choice. **Never** render a traffic light, sort proposals by score, or auto-select the top proposal. Confidence-based autonomous proceed is **Not demonstrated** (Brier 0.2416 ≥ base-rate 0.2397, AUC 0.635; no threshold reached precision ≥ 0.90 at coverage ≥ 0.10).
4. **Left/right pair warnings + Swap labels.** When both members of a left/right pair are present (or a queried label looks like the opposite side of an accepted region), warn explicitly and offer **Swap labels** as a first-class action. Left-label collapse is measured: `arm_left` 1/14 correct in Validation 2.
5. **Pixel-art banner.** Automatic localisation on pixel art measured correct ~1-in-6 (15.6%). On `kind == pixel_art` projects the UI shows a persistent banner: automatic proposals are unreliable here; manual selection is the supported path.
6. **Affected-region overlay.** For any preview, the canvas distinguishes **requested** region vs **destination** vs **holes** vs **vacated** areas, with pixel counts per class and an **outside-diff line** ("pixels changed outside the affected area: N"). If the engine cannot compute the outside-diff, the line reads **explicitly unavailable** — never silently omitted, never shown as 0.
7. **Degraded reasons in plain words.** A degraded preview says why, in user language ("fill left the right third smoothed — classical fill could not reconstruct detail"), not a boolean flag.
8. **Stale-region flows.** A stale region offers three explicit recoveries: **re-select**, **import mask**, **revalidate** (R6). No dead-end disabled button.
9. **Provider manager.** Downloading a model requires explicit confirmation **before any bytes move**, showing size, SHA-256, and licence. Download supports cancel; a hash mismatch is a **hard fail** (file quarantined/deleted, provider stays unavailable). The active env var (e.g. `SEMENT_SD_INPAINT_MODEL`) is shown so users can instead point at a local snapshot.
10. **Agent presence.** The same op log shows an `actor` per entry; agent-produced previews are badged and **never auto-committed**. An external change (CLI/MCP/other client wrote the project) raises a banner and **must never overwrite an open preview or an in-progress stroke** — the user resolves by reload-or-keep-local explicitly.
11. **Keyboard-only correction path.** Every mouse correction action (brush, polygon vertex, accept, swap, commit) has a keyboard equivalent. Focus order follows the layout.
12. **Accessibility.** WCAG AA contrast; status never encoded by colour alone (dashed/solid, labels, icons carry meaning too).

### Anti-patterns (rejected in review, no exceptions)

Auto-apply of proposals; merged/single confidence numbers; traffic-light or sorted-by-score proposal lists; hidden expansion (silently growing the affected area); chat-primary UI (the canvas is primary, any agent chat is secondary); modal spinners that block the canvas (use progress + cancel, §5); silent downloads; silent provider fallback; silent clamping; fake availability (a provider is shown available only when its weights verify — see [performance-and-resource-management.md](performance-and-resource-management.md) for `missing_weights` honesty).

## 4. Engine API requirements driven by this UI (R1–R10)

The desktop is a consumer. These are engine obligations, not UI workarounds:

| # | Requirement | Desktop use |
|---|---|---|
| R1 | Proposals vs accepted regions split in schema; `accept_proposal` op with provenance (provider, params hash, source proposal id) on the accepted region | Dashed proposals; Use-as-is/Fix/Not-this-part |
| R2 | Ops target **accepted regions only**; targeting a proposal is an error, never an implicit accept | Prevents accidental edits to unreviewed masks |
| R3 | Pair/ambiguity diagnostics in `analyse` output (left/right pairing, near-duplicate boxes, label collisions) | Pair warnings, Swap labels |
| R4 | Affected breakdown on every preview: requested / destination / holes / vacated **counts and masks**, reasons, achieved tip (warp), outside-diff value **or explicit null** | Affected overlay, outside-diff line |
| R5 | `actor` + `plan_hash` on previews and op records | Agent presence, History drawer |
| R6 | `revalidate_region` (recompute appearance/staleness against current head or refuse with reason) | Stale-region recovery |
| R7 | Provider install metadata + explicit, cancellable, hash-verified install operations in the engine; `capabilities()` stays **pure** (no I/O, no downloads) | Provider manager |
| R8 | External-change detection: project revision/hash exposed so clients can diff head state and banner instead of clobbering | External-change banner |
| R9 | Manual mask editing as **engine ops** (brush stroke apply, polygon, lasso, grow, feather, invert, combine) — not UI-private rasterisation | Brush/Polygon/Lasso/Eraser tools |
| R10 | Progress + cancel for long ops (analyse, fill, structural), keyed by request id | Non-blocking canvas, cancel buttons |

## 5. Progress, cancel, and failure surfaces

- Long sidecar ops stream progress notifications by request id; the shell shows them inline (status bar / preview strip), never as a blocking modal.
- Cancel is real: the sidecar must abandon in-flight provider work at the next provider checkpoint and discard partial output. A cancelled op writes nothing.
- Sidecar crash ⇒ shell stays alive, canvas shows the last committed state, and the user gets "engine stopped — relaunch" with the crash reason if captured. The project on disk (project.db + CAS, see Docs-B storage decision) is the recovery source; see [security-and-privacy.md](security-and-privacy.md) §6.

## 6. Bundling and packaging

- **Base bundle:** manual, classical-telea, core-colour, core-warp, LaMa (Apache-2.0) only. No torch, no detector/segmenter weights.
- **Optional downloadable extras:** torch/GDINO/SAM/SD stacks, installed only through the provider manager (R7) with licence + hash confirmation. Until installed and verified, capabilities report honest `missing_weights`.
- **Signing:** sidecar binaries and the shell are code-signed (Windows Authenticode; macOS notarization where shipped). An unsigned sidecar must not start silently — the handshake (§1) plus signature failure both refuse.
- **Windows WebView2:** the evergreen bootstrapper needs network, which breaks offline installs. Decision recorded in ADR-0008: ship the **offline installer (~127 MB)** in the installer payload, or require a preinstalled WebView2 and fail the install check honestly. No silent network fetch at install time.
- **Linux:** WebKitGTK is the webview; packaging is AppImage/deb/rpm per channel decision, with the spike gate (§7) as the arbiter of whether WebKitGTK pen/tile performance is acceptable.

## 7. Spike gate (pre-condition, from ADR-0008)

Before the Tauri shell is built beyond a throwaway prototype, demonstrate on **each** target webview (WKWebView, WebKitGTK, WebView2):

1. Tiled 16 MP canvas pan/zoom at **60 fps** (512 px tiles, pyramid, LRU — §1).
2. Pen pressure + coalesced events delivered to the canvas with acceptable latency.
3. Sidecar round-trip: tile fetch + stroke commit (pointer-up → new mask blob) latency acceptable on the reference machine.

**Fail ⇒ Electron shell-only fallback** with the same TypeScript frontend and same sidecar protocol unchanged (see ADR-0008 for why Electron is fallback, not primary). Frontend/engine code must not be rewritten for the fallback; only the shell crate/app wrapper changes.

## 8. Evidence status (from Validation 2 gate)

| Capability | Status |
|---|---|
| Manual selection workflow | **Demonstrated** — reliable path for parts except single-person photos |
| Automatic part localisation | **Experimental** — 39.9% correct overall; pixel art 15.6%; left labels collapse |
| Segmentation provider architecture (GDINO→SAM behind registry) | **Limited** — oracle IoU 0.936 vs pipeline 0.287; detector semantics are the bottleneck |
| Structural warp in-canvas | **Limited** — endpoint errors 0.8–5.5 px in-canvas; every completed case degraded; pixel extend off-canvas unsupported |
| Desktop shell itself | **Not demonstrated** — no GUI exists yet; spike gate (§7) is the first evidence required |

## 9. Rejected shells (summary; full reasons in ADR-0008 / technology-evaluation.md)

- **Electron (fallback only):** >100 MB claimed Chromium, monthly Chromium treadmill; acceptable as fallback because frontend/sidecar are unchanged.
- **Qt/PySide:** best native pen support, but LGPLv3 compliance overhead plus GPL-only module traps are a poor fit for Apache-2.0 distribution; in-process crash/GIL coupling with the Python engine.
- **Flutter / egui / Slint / iced / Avalonia:** rejected with reasons in [technology-evaluation.md](technology-evaluation.md). Slint's custom royalty-free/GPL licence pollutes the Apache-2.0 story.
