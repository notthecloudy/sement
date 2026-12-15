# Production architecture — system boundaries

Status: **target**. Normative for M0–M4. Companion:
[overview.md](overview.md) diagrams, [domain-model.md](domain-model.md)
entities, ADR-0004 (runtime/shell), ADR-0005 (region lifecycle).

## 1. Responsibility split

| Layer | Owns | Explicitly does not own |
|---|---|---|
| **Engine core** (Python 3.12 library) | Schema/validation, plan hashing, selection resolution, op execution, compositing + preservation invariant, affected-area/stage sets, hash-chain history, single-writer lock, store read/write order, provider registry + session cache, coded errors | Rendering, input devices, process spawning of other clients, network, model downloads |
| **Store** (part of engine, `store.py` today) | CAS blobs, `project.db` transactions, `manifest.json` snapshot regeneration, blob-before-ref ordering, GC reachability | Any edit semantics; any provider knowledge |
| **Providers** | One capability each (`segment` / `inpaint` / colour / warp kernels), honest `status/reason`, licence + VRAM metadata, deterministic given seed where the model allows | Project paths, DB, region identity, gating/acceptance decisions, downloads at inference |
| **Desktop frontend** (TypeScript) | Tile pyramid rendering (512 px tiles, LRU), pan/zoom, pen/mouse input capture, **client-side mask-stroke rasterisation**, preview overlays, proposal accept/correct affordances, progress/cancel UI | Colour/warp/fill maths, compositing, plan hashing, confidence interpretation, any direct blob/DB access |
| **Tauri shell + Rust supervisor** | Window/webview lifecycle, spawning/monitoring the PyInstaller sidecar (health, restart, bounded logs, cancel), file dialogs, allow-listed capabilities, user-chosen export path handoff | Edit logic of any kind; protocol semantics beyond transport framing |
| **Sidecar adapter** (Python, in sidecar process) | Newline JSON-RPC framing ↔ `Engine` calls, request validation at the edge, CAS-ref/file-ref marshalling | Duplicate engine logic; pixels in JSON payloads |
| **MCP server** (separate Python stdio process, `mcp==2.3.0`) | Tool definitions mapping 1:1 to Engine API, workspace confinement, actor stamping (`agent`) | Edit logic, file parsing beyond delegating to engine, spawning/be­ing spawned by the desktop shell |
| **CLI** (reference client) | Argument parsing → Engine calls, JSON rendering | Any semantics not in Engine |
| **Python SDK** | Typed facade over Engine (same calls CLI/MCP use) | Separate business rules; a second store implementation |

## 2. What must NOT cross a boundary

1. **No editing logic in UI or MCP.** Compositing, feathering, warp
   geometry, colour maths, affected-area computation and plan hashing
   exist exactly once: in the engine. A frontend/MCP reimplementation
   is a defect even if outputs match today, because the preservation
   invariant must be checkable in one place.
2. **No pixels in RPC.** Sidecar JSON-RPC, MCP tool arguments and
   Tauri invokes carry CAS hashes, file refs, tile refs and scalar
   params — never base64 stroke payloads, never full frames per input
   event. Preview streaming is tile-by-CAS-ref.
3. **No downloads in inference.** Engine/CLI/MCP/sidecar code paths
   contain no network fetch. Weights enter only via user-configured
   local paths (hash-pinned). The optional generative-tier download is
   a desktop-shell, user-triggered action outside the sidecar.
4. **No model weights in a project.** Weights are never CAS blobs,
   never inside `project.db`, never in the snapshot. A project copied
   to another machine must not carry (or require) weights to open.
5. **No provider identity in engine identity.** Providers return
   drafts; the engine mints region UUIDs and stamps provenance. A
   provider-supplied ID is data (kept in provenance payload if needed),
   never a key.
6. **No mutation of immutable records.** Source image, accepted/
   proposal mask records and committed blobs are write-once. Correction
   creates a new record (ADR-0005).
7. **No second writer.** No layer opens `project.db` for writing except
   through the engine lock. The frontend never touches the project dir;
   the shell touches only paths the user picked.
8. **No scores as probabilities across the API.** Confidence fields
   travel as named raw fields (`detection`, `label`, `mask_iou_pred`);
   clients must not merge them into a single "confidence" float or
   render a band that the evidence does not support (n=143 supports
   none).
9. **No shell from the webview.** Tauri capabilities are an explicit
   allow-list; the frontend receives typed invoke results only.

## 3. Trust boundaries

Untrusted inputs: project files opened from elsewhere (DB rows,
snapshot JSON, blobs), mask import files, model weight files,
MCP client requests, user-downloaded generative assets, image files
(decoders are parsers of hostile input — size/pixel limits apply at
ingest, FR-ING). Trusted computing base: engine + store code, the
sidecar adapter's edge validation, the supervisor's spawn list.

```mermaid
flowchart LR
    subgraph UNTRUSTED["Untrusted zone"]
        PDIR["Project dir from disk<br/>(db rows, snapshot, blobs)"]
        IMP["Imported masks / images"]
        WGT["User model weight files"]
        AGENT["MCP client (agent host)"]
        WEB["Webview content<br/>(frontend JS)"]
    end
    subgraph TCB["Trusted computing base"]
        EDGE["Edge validation<br/>schema · path jail · size limits"]
        ENG["Engine core + store"]
        SUP["Rust supervisor<br/>fixed-argv spawn, capability allow-list"]
    end
    PDIR --> EDGE
    IMP --> EDGE
    WGT -->|"hash-pinned, user paths only"| ENG
    AGENT -->|"stdio tools, workspace-jailed"| EDGE
    WEB -->|"typed invokes only; no fs/shell/net"| SUP
    EDGE --> ENG
    SUP -->|"stdio JSON-RPC, CAS refs"| ENG
```

Rules at the boundary:

- Everything from disk is validated as if hostile: schema version
  checked, blob hashes verified on open/verify, relation targets must
  exist, derived caches recomputed — never trusted because a snapshot
  says so. (Snapshot is a convenience copy; DB + blob hashes are the
  evidence.)
- MCP requests are jailed to the workspace root: absolute paths outside
  it, `..` traversal, and symlink escapes are rejected with coded
  errors (existing PoC confinement, retained).
- Frontend JS is treated as compromise-prone: it can request tiles and
  submit rasterised strokes/params, nothing else. A hostile webview
  must not be able to write the DB, read arbitrary files, or spawn
  processes.
- Model files are untrusted data loaded by a pinned loader stack; a
  hash mismatch against the recorded pin refuses the provider
  (`missing_weights`-style coded refusal), it does not "try anyway".

## 4. Processes & supervision

```mermaid
sequenceDiagram
    participant U as User
    participant T as Tauri shell (Rust supervisor)
    participant F as TS frontend
    participant S as Python sidecar (Engine)
    participant M as MCP server (separate process)
    participant H as Agent host

    U->>T: launch / open project
    T->>S: spawn (fixed argv), attach stdio
    S-->>T: ready (capabilities + lock acquired)
    T->>F: load UI webview
    F->>T: invoke get_tiles(ref)
    T->>S: JSON-RPC tile refs (512px, pyramid)
    S-->>F: tile CAS refs via supervisor
    F->>T: stroke (pointermove, coalesced) — local raster only
    F->>S: pointerup → mask file → CAS ref
    S-->>F: preview metrics + tile refs
    U->>F: confirm commit
    F->>S: commit(result_id, actor=user)
    S-->>F: new head_op
    Note over T,S: sidecar crash ⇒ supervisor restarts,<br/>lock released, DB intact (blob-before-ref)
    H->>M: spawn (agent host owns lifecycle)
    M->>S: same Engine API — contends for the same project lock
    alt lock held by sidecar
        M-->>H: E_PROJECT_LOCKED (fail fast, no merge)
    end
```

- **Sidecar supervision.** The Rust supervisor owns exactly one sidecar
  per open project: spawn with fixed argv, health ping, request
  timeout/cancel, bounded stderr capture, restart-on-crash with the
  project lock re-acquired. It never interprets RPC semantics.
- **MCP is a separate process** with its own lifecycle owned by the
  agent host. It is never a child of Tauri and the sidecar is never a
  child of MCP. Both are Engine clients; §5 decides contention.
- **CLI/SDK** run in-process (library) or as short-lived processes per
  invocation (CLI), still through the same lock.
- **Crash model.** Kill at any point: worst case is a started-but-
  unreferenced blob (written before its DB transaction) or a stale
  lock file cleared on next open after PID/hash check. Never a DB
  reference to a missing blob (FR-STO-2 ordering).

## 5. Single-writer lock

- One write lock per project: lockfile (`project.lock`, contains
  pid + boot-id + timestamp) **and** the SQLite write transaction are
  both required; either failing ⇒ `E_PROJECT_LOCKED`.
- Long-lived holders: desktop sidecar for the session; MCP/CLI/SDK
  acquire per mutating call batch. Readers: snapshot/DB reads allowed
  under lock only via the engine (no cross-process read skew guarantees
  beyond a single transaction's snapshot).
- Contention policy is fail-fast with a coded error and the holder's
  pid/type (so a user can close the desktop before an agent commits).
  No queueing, no merge, no last-writer-wins.
- Stale lock (holder pid dead on same boot) is broken on open and the
  breakage is logged into the analysis/activity record, never silent.

Status of this layering: engine/CLI/MCP/store boundaries are
**Demonstrated** in PoC form (manifest-only store, pending previews).
Sidecar/supervisor/frontend are **Not demonstrated** until the M2
spike (ADR-0004) passes; the Electron fallback changes only the shell
row of the table above.
