# M2 report — Desktop (spike-gated)

Branch `m2-desktop`. Commits: spike `502f683`, frontend `6be1f8e`,
bridge `316a7c2`, shell `545f99e`. Evidence: `../desktop/spike-results.md`,
`../desktop/research-and-design.md`, `../desktop/implementation.md`,
`apps/desktop/README.md`, plus test runs quoted below (2026-12-16, this host).

## Verdict

**M2 complete ON LINUX, WITH EXCEPTIONS. Roadmap exit criteria are NOT
fully met. Do not read this report as a full exit-criteria pass.**

Roadmap exit criteria (`implementation-roadmap.md`, M2): clean-machine
offline install on Linux + Windows; spike gate passed (or Electron
fallback invoked and documented); manual editing fully usable in the GUI
with zero downloads. Against that bar:

- **Windows clean-machine install: untested** (host limitation — Linux
  host only). No Windows artifact has been built or smoked.
- **AppImage bundling FAILED** in the production shell lane
  (`failed to bundle project: failed to run linuxdeploy`, verbatim,
  `apps/desktop/README.md`). The `.deb` works and is the shipped Linux
  artifact for now. See §8 for the spike-lane AppImage difference.
- **Live Tauri UI click-through: not done.** Shell smoke proves
  process + handshake + sidecar child only. The frontend workflow is
  proven separately via dev-bridge Chromium runs (§3), not inside the
  Tauri webview.
- **Pen gate T2: BLOCKED-hardware.** No tablet on this host; real-pen
  pressure/tilt/coalesced truth unknown on all three webviews.
- **macOS: untouched.** No DMG, no WKWebView evidence, no signing.

Electron fallback is **not** triggered by Linux evidence (spike
recommendation, `spike-results.md`), but the ADR-0008 condition is also
not discharged: it requires gate passage on each webview plus real-pen
proof. Neither exists yet.

## Implemented modules

| Module | Location | What shipped |
|---|---|---|
| Frontend | `apps/web` | Canvas WebGL2 tiled (512 px tiles, pyramid), tools (brush/eraser/polygon/lasso/rect/ellipse/hand/zoom class), Regions / Properties / Providers panels, History, pending-preview flow, keyboard handling (Space pan, Ctrl+Space zoom, Ctrl+wheel zoom, `preventDefault` verified in spike T7), HeroUI 3.2.9 shell primitives only, custom canvas |
| Dev bridge | `src/sement/dev_bridge.py` | Stdlib `ThreadingHTTPServer` on 127.0.0.1:8765 (`--port` overridable; lane smoke used :8899), `POST /rpc` 24-method whitelist, `POST /upload`, `GET /file` workspace-confined, `GET /health` (enriched). Dev-only; never shipped in the bundle |
| Production sidecar | `src/sement/sidecar.py` | Stdio JSON-RPC, 24-method whitelist enforced in Python, `__handshake__` triple, EOF-on-stdin clean exit (0) |
| Tauri shell | `apps/desktop` (`src-tauri/src/main.rs`) | Rust supervisor, no engine logic: `engine_rpc`, `engine_handshake`, `set_workspace` (kill+respawn+handshake), `pick_workspace` (dialog), `write_workspace_file` (basename-sanitised, 25 MB cap, `<workspace>/uploads/` only), `workspace://file/<rel>` confined serving, `ExitRequested` kills sidecar child |
| Packaging | `apps/desktop/scripts/build-sidecar.sh` | PyInstaller **onedir** chosen over onefile (measured, §8); onedir tree ships as Tauri resource, supervisor spawns `<resource_dir>/sidecar/sidecar` |

## End-to-end evidence

- **des-2 live Chromium flows** (frontend lane, via dev bridge, not
  Tauri): brush commit through `apply_mask_op`; recolour
  preview→Keep (head #1); pair warning surfaced; `outside_diff == 0`
  line reported. These prove the frontend↔bridge↔engine path in a real
  browser engine. They do **not** prove the same flows inside
  WebKitGTK.
- **Bridge smoke :8899**: dev bridge served `/health` + RPC round-trips
  on the lane's chosen port (default 8765 in code).
- **Shell smokes**: dev-sidecar mode (`SEMENT_DEV_SIDECAR=1`) spawn +
  handshake; deb extracted-tree smoke — frozen sidecar child spawns,
  handshake OK, **no orphan processes** after kill.
- **Deb built**: `sement_0.1.0_amd64.deb`, 130 MB (§8).

## Spike gate results (T1–T8)

From `spike-results.md` (Linux host, WebKitGTK 4.1 / 2.54.4,
RTX 3050, 1920×1080 DPR 1). Numbers verbatim from that doc.

| Gate | Verdict | Evidence |
|---|---|---|
| T1 WebGL2 tiled soak | **PASS (short)** | 59.5–59.8 fps, p95 18 ms (dev) / 20 ms (release), 25 s × 3 runs, zero context-lost. `MAX_TEXTURE_SIZE = 32768`. Caveat: 25 s ≠ 30 min criterion; DPR 2 untested; procedural shader, not per-tile texture uploads |
| T2 Pen truth table | **BLOCKED-hardware** | No tablet. Synthetic dispatch: pressure/width/height/twist/tangential ✓; tiltX/tiltY ✗ (WebKitGTK ctor ignores tilt init: dispatched 15/−10, received 90/0); coalesced length 0 for synthetic |
| T3 HiDPI | **BLOCKED** (measured parts pass) | Single 1× display: DPR 1.5/2/3 + hotplug untestable. Backing store ≈ CSS × DPR (±2 px); `ResizeObserver` fired correctly; pointer self-test max error 0 px over 4 synthetic points |
| T4 Sidecar | **PASS** | Dev bridge 7 passed at spike time (17 by M2 close, §7). Stdio sequential ×100: p50 0.224 ms, p95 0.396 ms, max 0.463 ms; pipelined ×20: p50 2.006 ms. Frozen onedir smoke: capabilities + import_image in 591 ms incl. startup. ADR asks 10k sequential + 100 parallel — measured 100 + 20 pipelined; 10k ≈ 2–3 s is linear extrapolation, not measured |
| T5 Packaging Linux | **PASS (Linux only)** | Spike lane: deb/rpm/tar.gz 3.05 MiB each, AppImage 106.93 MiB (§8). Windows/macOS BLOCKED-platform |
| T6 HeroUI in WebKitGTK | **PASS** | Light/dark computed styles differ correctly (oklch tokens); dialog opens; no unstyled flash. Full keyboard/a11y walkthrough not done |
| T7 Shortcuts | **PASS (Linux synthetic)** | Space, Ctrl+Space, Ctrl+wheel `defaultPrevented`; controls (KeyA, plain wheel) false. Other OSes BLOCKED-platform |
| T8 Stroke throughput | **FAIL (literal criterion)** | Criterion (research doc): "replay 10k dabs, no frame stall > 16 ms". Measured (2D mask canvas, 250 stamps/frame, 3 runs): mean 16.45/18.28/16.43 ms, p95 25/23/18 ms, max 26/80/25 ms, >16 ms count 15–20/40. Literal reading fails — but 60 Hz vsync nominal interval is 16.7 ms, so >16 ms counts are quantization, not stalls; worst single spike 80 ms (run 2 only); dab work never saturated a frame. Spike doc recommends production criterion ">2 frames missed" (≥33 ms) |

## UI research conclusions

- **HeroUI adopted, narrowly**: `@heroui/react` 3.2.9 exact pin,
  Apache-2.0 core verified via npm metadata + LICENSE (rechecked at
  adoption per research doc action). Used for shell primitives only
  (button/dialog/slider/tabs et al.); canvas, overlays, brush cursor,
  and region tree are custom code. React 19.3.1, Tailwind v4, icons
  from `lucide-react` only. Pro tier not bought (no editor-critical
  gated components).
- **Patterns borrowed** from Krita/GIMP/Photoshop-class editor docs
  (`research-and-design.md` §Interaction patterns): Space=pan,
  Ctrl+Space=temporary zoom, cursor-anchored wheel zoom, dab-stamp
  brush (spacing ≤25% size), fg/bg pair (X swap / D reset),
  boolean selection modes, Ctrl+click thumbnail = selection-from-region,
  layer/mask docker conventions, linear clickable history, remappable
  shortcuts. One deliberate divergence: our own compare toggle (no
  official mirror-view pattern found in Krita docs).
- **Design tokens**: `apps/web/src/index.css` (`@theme` / CSS variables,
  oklch). T6 proved oklch/color-mix parse and theme correctly in
  WebKitGTK 4.1.

## Platform compatibility

| Platform | Status |
|---|---|
| Linux (Arch, WebKitGTK 4.1 / 2.54.4) | **Verified (this host)**: deb built + extracted-tree smoke; dev sidecar smoke; T1/T4/T6/T7 pass as above. Deb depends on system `webkit2gtk-4.1` — distro variance risk stands. AppImage production build failed (§8) |
| Windows | **NOT TESTED.** No build attempted. Open decisions: NSIS installer, WebView2 offline payload ~127 MB vs Evergreen assumption (ADR-0008), clean-machine smoke |
| macOS | **NOT TESTED.** WKWebView WebGL2/pen unproven; signing + notarization mandatory ($99/yr Apple Developer, per ADR-0008/research doc); `externalBin` notarization has an open upstream issue (#11992) |

## Tests

Run 2026-12-16 on this host (this report's author, not lane-copied):

```
212 passed, 3 skipped in 18.38s
```

```
 Test Files  3 passed (3)
      Tests  44 passed (44)
```

- Python full suite: **212 passed, 3 skipped** (`uv run pytest -q`).
  Exact tail line: `212 passed, 3 skipped in 18.38s`.
- `tests/test_dev_bridge.py`: 17 tests (bridge lane `316a7c2`).
- `tests/test_sidecar.py`: 6 tests.
- Frontend: **44 passed, 3 files** (`npm --prefix apps/web test`,
  vitest). Exact tail: `Tests  44 passed (44)`.
- Spike logs: `desktop-spike/logs/spike-results-{run2,run3,release}.json`,
  `desktop-spike/perf/sidecar-bench.json` (referenced, not re-run here).
- Skips are env-gated (provider/weights-dependent tests); count 3,
  matching M1's skip count.

## Performance measurements

All rows labelled: **measured-here** = measured on this host in M2
lanes; **claimed/extrapolated** = stated in source docs without direct
measurement at that scale.

| Metric | Value | Source |
|---|---|---|
| Sidecar RPC sequential ×100 | p50 0.224 ms, p95 0.396 ms, max 0.463 ms | measured-here (spike bench) |
| Sidecar RPC pipelined ×20 | p50 2.006 ms, p95 3.438 ms | measured-here |
| Sidecar first-call startup (python) | 306 ms; kill+restart recovery 319 ms | measured-here |
| Frozen onedir smoke (spike) | capabilities + import_image 591 ms incl. startup | measured-here (spike build, 271 MB, no onnxruntime) |
| Handshake `--onedir` 334 MB | 421–448 ms cold, 4 runs | measured-here (shell lane) |
| Handshake `--onefile` 124 MB | 1572–1646 ms cold, 3 runs | measured-here (shell lane) |
| T1 frame stats | 59.5–59.8 fps, p95 18–20 ms, 25 s soaks | measured-here (caveats §T1) |
| T8 stroke replay | p95 18–25 ms, worst spike 80 ms | measured-here |
| deb (production shell) | 130 MB | measured-here |
| onedir sidecar tree | 334 MB extracted | measured-here |
| AppImage (spike lane) | 106.93 MiB | measured-here (spike lane) |
| AppImage (production shell) | **FAILED** — `failed to bundle project: failed to run linuxdeploy` | measured-here (shell lane) |

**AppImage discrepancy, honestly**: the spike lane's AppImage
succeeded (106.93 MiB, bundles the WebKitGTK stack, minimal shell +
no 334 MB sidecar tree). The production shell's AppImage failed at
linuxdeploy with the 334 MB onedir resource tree in the AppDir.
Root cause unknown — size, resource-tree layout, and linuxdeploy
plugin behaviour are all candidates; nobody has isolated it. The deb
is unaffected (different bundler path) and is the shipped Linux
artifact until this is resolved.

**Onedir rationale**: onedir (334 MB, ~0.42 s handshake) over onefile
(124 MB, ~1.6 s): the shell respawns the sidecar on every workspace
change, and onefile pays `_MEI` temp-extraction per spawn. Respawn
cost, not disk size, drove the choice.

## Remaining risks (prioritised)

1. **AppImage failure** — root cause unknown (linuxdeploy vs
   334 MB resource tree). Deb works; AppImage target may be dropped.
2. **Live protocol/picker paths unexercised** — `workspace://` serving
   and `pick_workspace` are wired and unit/smoke-covered but have no
   live click-through evidence in the Tauri webview; frontend does not
   yet call `pick_workspace` (`apps/desktop/README.md` known limits).
3. **Pen + DPR hardware gates** — T2 blocked everywhere; T3 DPR 2
   untested; T1 full 30 min soak unrun. Real-tablet failure on any
   webview triggers the ADR-0008 Electron fallback.
4. **Windows/macOS packaging + signing** — WebView2 offline decision
   (~127 MB) open; macOS signing/notarization cost and lead time
   (ADR-0008); no clean-machine smoke on either OS.
5. **Bundle size** — 334 MB onedir dominates the 130 MB deb's payload
   rationale; revisit onefile trade-off only with respawn-cost data
   on target hardware (current data favours onedir).
6. **Frontend mask probing assumes CAS layout** until the bridge
   serves blob ids — probing by path breaks when blob serving lands.
7. **Single ~507 kB JS chunk** — no code-splitting; startup/parse cost
   in low-end webviews unmeasured.

## Explicitly unfinished

- R7 provider install flow in UI — Providers tab is status-only
  (honest `missing_weights` reporting; no download/confirm/cancel/hash
  flow wired in the frontend yet).
- Live click-through QA inside the Tauri shell (dev-bridge Chromium
  evidence substitutes today; not equivalent).
- Windows and macOS builds; code signing and notarization (all OSes).
- Auto-update — out of scope for M2, unchanged.
- **M3 gate: unchanged and still blocked.** This report does not
  start M3 and does not argue its gate numbers.
- M4 scope unchanged.

## Exact next steps (ordered)

1. Exercise `workspace://` + dialog picker live in the Tauri shell;
   fix AppImage bundling or formally drop the AppImage target.
2. Windows clean-machine smoke; close the WebView2 offline-payload
   decision (§ADR-0008).
3. macOS WKWebView: run T1 (DPR-2 soak) and T2 (real pen) there.
4. Sign/notarize the deb (and any reinstated AppImage) — SBOM +
   licensing gate per roadmap cross-cutting items applies before
   binary release.
5. R7 download flow in the Providers tab (confirm with size +
   SHA-256 + licence, cancel, hash hard-fail) on top of existing
   status reporting.
6. Only then: M3 gate evaluation. No M3 work before its gate fails or
   passes on evidence.
