# Desktop spike results (M2, Linux host)

Date: 2026-12-15. Host: Arch Linux (CachyOS kernel 7.3.7-2), branch
`m2-desktop`. Scope: ADR-0008 spike gates T1–T8 from
`research-and-design.md`, executed on this machine only. Real display
(`DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-1`); every GUI launch was
timeout-killed. Synthetic inputs are labelled SYNTHETIC everywhere;
no tablet hardware exists on this host and no pen result is fabricated.

Artifacts in repo (uncommitted): `desktop-spike/**`,
`src/sement/dev_bridge.py`, `tests/test_dev_bridge.py`, this file.
Raw frontend logs: `desktop-spike/logs/spike-results-{run2,run3,release}.json`.

## Environment truth table

| Item | Measured |
|---|---|
| OS / kernel | Arch Linux rolling / `7.3.7-2-cachyos-eac x86_64` |
| cargo / rustc | 1.98.1 / 1.98.1 |
| node / npm | v26.14.0 / 12.2.3 (.venv python 3.12.16) |
| GPU | NVIDIA GeForce RTX 3050 (`nvidia-smi -L`) |
| Display | single 1920×1080, `devicePixelRatio = 1` (Wayland) |
| webkit2gtk-6.0 pkg-config | **NOT found** |
| webkit2gtk-4.1 pkg-config | **2.54.4** (`/usr/lib/pkgconfig/webkit2gtk-4.1.pc`) |
| gtk+-3.0 / libsoup-3.0 / glib | 3.24.52 / 3.8.1 / 2.90.2 |
| Tauri (resolved) | crate `tauri 2.13.1`, `@tauri-apps/cli 2.13.1`, `@tauri-apps/api ^2.13.0` |
| WebKitGTK JS UA | `Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 ... Safari/605.1.15` |
| WebGL2 renderer string | masked: `Apple GPU` / `Apple Inc.` (unmasked ext), raw: `WebKit WebGL`; `MAX_TEXTURE_SIZE = 32768` |
| Frontend stack | React 19.3.1, Vite 8.4.4, Tailwind 4.3.5, `@heroui/react` 3.2.9 (exact pin) |
| Network | used: npm install 102 pkgs ~21s; cargo crates; linuxdeploy tools for AppImage (~35 MB into `target/`) |

## Gate verdicts

### T1 WebGL2 tiled canvas soak, Linux — PASS (short soak; full criterion not run)

Minimal Tauri 2.13.1 app; WebGL2 fragment-shader scene parameterised by a
512 px tile grid over a virtual 4000×4000 (16.0 MP, 64 tiles, pyramid
4000/2000/1000/500) image; auto-pan/zoom (zoom 0.4–1.8× equivalent),
frame deltas logged to JSON via Tauri `write_log` command. 25 s soaks,
real display, DPR 1 (host display is 1× — DPR 2 not testable here):

| Run | Backing store | Frames | mean | p50 | p95 | p99 | max | >33 ms | ctx-lost |
|---|---|---|---|---|---|---|---|---|---|
| dev | 530×420 | 1494 | 16.71 ms | 17 | 18 | 23 | 66 | 2 | 0 |
| dev | 884×420 | 1489 | 16.77 ms | 17 | 18 | 22 | 96 | 3 | 0 |
| release | 1784×420 | 1486 | 16.80 ms | 17 | 20 | 27 | 114 | 8 | 0 |

Mean ≈ 59.5–59.8 fps in all runs (vsync-locked 60 Hz panel; the >16 ms
count in raw logs is dominated by the 16.7 ms vsync interval itself).
No `webglcontextlost` in any run. Caveats: 25 s ≠ the 30 min criterion;
DPR 2 untested; shader is procedural per-pixel, not per-tile texture
uploads, so texture-bandwidth/LOU pressure is **not** measured here.

### T2 Pen truth table — BLOCKED-hardware

No tablet on this host. Harness records real `PointerEvent`s when they
occur (physical mouse events were captured during runs, tilt 0).
SYNTHETIC ctor dispatch (`pointerType:"pen"`, pressure 0.5/0.7,
width/height 2, tiltX 15, tiltY −10, twist 30, tangentialPressure 0.2):

| Field | Dispatched | Received (WebKitGTK 2.54.4) |
|---|---|---|
| pressure | 0.5 / 0.7 / 0 | 0.5 / 0.7 / 0 ✓ |
| width / height | 2 / 2 | 2 / 2 ✓ |
| twist | 30 | 30 ✓ |
| tangentialPressure | 0.2 | 0.2 ✓ |
| tiltX / tiltY | 15 / −10 | **90 / 0** ✗ (ctor ignores tilt init) |
| coalesced events | — | `getCoalescedEvents()` length 0 for synthetic |

Real-pen pressure/tilt/coalesced/capture truth remains unknown on all
three webviews. This is the largest remaining ADR-0008 risk.

### T3 HiDPI — BLOCKED (single 1× display; measured parts pass)

- `devicePixelRatio = 1`, screen 1920×1080. DPR 1.5/2/3 and mixed-monitor
  hotplug: **BLOCKED** on this host.
- Backing store ≈ CSS × DPR (884×420 backing vs 882×418 CSS at DPR 1;
  ±2 px rounding).
- Synthetic resize: `ResizeObserver` fired on container 60%→100% width
  change (528→882 px); no DPR-change event occurred (none expected).
- Pointer accuracy self-test (SYNTHETIC, known client coords):
  received client coords exact, **max error 0 px** over 4 points.

### T4 Sidecar — PASS

**(a) Dev bridge** `src/sement/dev_bridge.py` (stdlib
`ThreadingHTTPServer`, 127.0.0.1:8765, `--workspace` required):
`POST /rpc` whitelist = 24 `WorkspaceTools` public methods only (no
shell, no generic fs), `GET /file` workspace-confined, `GET /health`.
Tests: `.venv/bin/python -m pytest -q tests/test_dev_bridge.py` →
**7 passed** (health, capabilities round-trip, import_image →
import_manual_masks → preview_recolour → commit_preview over HTTP,
`/file` serving + `../`/absolute traversal 403, rpc absolute-outside
rejected `E_INVALID_PATH`, unknown/shell methods `E_UNKNOWN_METHOD`).

**(b) Stdio JSON-RPC** `desktop-spike/sidecar_rpc.py`, 100 sequential +
20 pipelined `capabilities` calls (`desktop-spike/perf/sidecar-bench.json`):

| Phase | p50 | p95 | max |
|---|---|---|---|
| sequential ×100 | 0.224 ms | 0.396 ms | 0.463 ms |
| pipelined ×20 (one pipe) | 2.006 ms | 3.438 ms | 3.596 ms |

First-call startup 306 ms (python); kill+restart recovery OK (319 ms).

**(c) PyInstaller 6.22.3 onedir** (`uv` venv at `/tmp/opencode/spike-venv`):
build 19 s, bundle **271 MB** (opencv/numpy dominated; onnxruntime not
bundled — `lama-onnx` correctly reports unavailable). Frozen binary
smoke: `capabilities` + `import_image` (created project) in 591 ms
total including startup. Not committed (kept in `/tmp/opencode/spike-dist`).
Open shape question: Tauri `externalBin` wants a single file; onedir
folder bundling vs onefile (slow temp-extraction, `_MEI` issues per
research doc) is **unverified** — needs a dedicated packaging spike.

Scale note: ADR T4 asks 10k sequential + 100 parallel; measured 100 +
20 pipelined (single-threaded stdio queues by design; p50 service
time ~0.22 ms ⇒ 10k ≈ 2–3 s extrapolates linearly, not measured).

### T5 Packaging, Linux — PASS (Linux only); Windows/macOS BLOCKED-platform

`tauri build` (release compile 2m54s; first attempt failed verbatim
`couldn't find a square icon to use as AppImage icon` with empty
`bundle.icon` — fixed with a real 512² icon, retry 78 s):

| Artifact | Size |
|---|---|
| `sement-spike_0.1.0_amd64.deb` | 3.05 MiB |
| `sement-spike-0.1.0-1.x86_64.rpm` | 3.05 MiB |
| `sement-spike_0.1.0_x86_64.tar.gz` (pacman) | 3.05 MiB |
| `sement-spike_0.1.0_amd64.AppImage` | 106.93 MiB (bundles WebKitGTK stack) |
| release binary | 13 MB |

Windows (NSIS + offline WebView2 payload ~127 MB decision) and macOS
(signing/notarization, $99/yr) cannot be tested on this host —
**BLOCKED-platform**, steps per ADR-0008/research doc. Linux deb
depends on system `webkit2gtk-4.1` (distro variance risk stands).

### T6 HeroUI in WebKitGTK — PASS

`@heroui/react` 3.2.9 (Apache-2.0 per package metadata) button/dialog/
slider/tabs rendered light + dark (`data-theme` sections). Computed
styles from run log (`spike-results-run3.json`):

- Theme-token probes (`bg-background`/`text-foreground`): light
  `oklch(0.9702 0 0)` bg / `oklch(0.2103 …)` fg vs dark `oklch(0.12 …)` /
  `oklch(0.9911 0 0)` — **differ ✓** (oklch/color-mix parse in WebKitGTK).
- Primary button bg identical both themes (`oklch(0.6204 0.195 253.83)`, accent — expected).
- Tab fg: light `oklch(0.2103 …)` vs dark `oklch(0.9911 0 0)` ✓.
- Dialog opened programmatically: `[role="dialog"]` present with text
  "Spike dialog / Dialog body (T6). Close" ✓.
- No unstyled flash observed (screenshot `spike-shot2.png` during soak:
  styled buttons/sliders/tabs in both themes). Full keyboard/a11y
  walkthrough not done (screen-reader pass remains).

### T7 Shortcuts — PASS (Linux synthetic); other OSes BLOCKED-platform

SYNTHETIC dispatch, app handler `preventDefault`s Space, Ctrl+Space,
Ctrl+wheel (verified via `dispatchEvent` return + `defaultPrevented`):

| Event | defaultPrevented |
|---|---|
| Space | true |
| Ctrl+Space | true |
| KeyA (control) | false |
| wheel Ctrl | true |
| wheel plain (control) | false |

Real-OS key differences (macOS Cmd, WebView2 accelerators) untested.

### T8 Stroke throughput — FAIL (literal criterion)

SYNTHETIC replay: 10,000 dabs (250/frame, Lissajous path, radius 3–12 px)
on a 2D mask canvas; rAF deltas during replay, three runs:

| Run | Frames | mean | p95 | max | >33 ms |
|---|---|---|---|---|---|
| 1 | 40 | 16.45 ms | 25 | 26 | 0 |
| 2 | 40 | 18.28 ms | 23 | 80 | 1 |
| 3 | 40 | 16.43 ms | 18 | 25 | 0 |

Literal "no stall >16 ms" fails — but at a 60 Hz vsync the nominal
frame interval is 16.7 ms, so >16 ms counts (15–20/40) are quantization,
not stalls. Practically: no sustained stall; worst single spike 80 ms
(run 2 only). Dab work itself (250 stamps/frame) never saturated a
frame. A production criterion should be ">2 frames missed" (≥33 ms).

## Recommendation (per ADR-0008)

**Electron fallback is NOT triggered by Linux evidence.** WebGL2 on
WebKitGTK 4.1 (2.54.4, RTX 3050) held a 25 s ×3-run vsync-locked soak
with zero context loss; HeroUI 3.2.9 renders/themable correctly;
sidecar latency is sub-ms; Linux packaging works end-to-end.

But the ADR-0008 condition is **not yet discharged**: it requires the
gate on *each* webview (WKWebView, WebView2 still BLOCKED-platform
here) and real-pen proof (T2 BLOCKED-hardware everywhere). Synthetic
tilt loss in WebKitGTK's `PointerEvent` constructor is a warning sign
to check against real hardware, not proof of hardware tilt loss.

Proceed with a Tauri prototype; do not commit the production shell
until: (1) real-tablet T2 on Linux at minimum, (2) onefile-vs-onedir
`externalBin` packaging decision measured, (3) a ≥30 min DPR-2 soak
on a HiDPI display (or explicit criterion amendment), (4) Windows/
macOS packaging spikes. If real pen data fails on any webview, the
ADR fallback (Electron, shell-only swap) activates unchanged.

## Reproduce

```fish
.venv/bin/python -m pytest -q tests/test_dev_bridge.py
.venv/bin/python desktop-spike/perf/sidecar_bench.py --workspace /tmp/opencode/spike-ws
npm run dev --prefix desktop-spike/frontend   # vite :5173
cargo build --manifest-path desktop-spike/src-tauri/Cargo.toml
SPIKE_LOG_DIR=$PWD/desktop-spike/logs timeout 50s desktop-spike/src-tauri/target/debug/sement-spike
frontend/node_modules/.bin/tauri build        # from desktop-spike/
```

Known harness hazards found (recorded for reuse): debug Tauri binaries
load `devUrl` (:5173) not embedded dist; React StrictMode double-mount
double-dispatches synthetic events against singleton log state —
spike page guards with a run-once flag and ships without StrictMode.
