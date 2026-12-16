// Engine bridge contract (dev-runnable M2 frontend).
//
// Transport-agnostic client for the Python engine bridge
// (`sement.dev_bridge`, implemented by the spike lane in parallel):
//   Base URL: env VITE_ENGINE_URL, default http://127.0.0.1:8765
//   GET  /health -> {ok, engine_version, schema_version, workspace}
//   POST /rpc {method, params} -> {result} | {error:{code,message}}
//   POST /upload {name, data_base64} -> {path}
//   GET  /file?path=<workspace-relative> -> bytes
//
// Methods are WorkspaceTools plain functions (workspace bound server-side
// from the bridge's --workspace flag); `project` is a workspace-relative path.
//
// In the Tauri shell (apps/desktop), TauriTransport invokes Rust commands
// (engine_rpc / engine_handshake / write_workspace_file) over the stdio
// sidecar; transport selection is `window.__TAURI__` present -> Tauri.

export class EngineError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(message);
    this.code = code;
    this.name = "EngineError";
  }
}

/* ------------------------------------------------------------------ types */

export interface Confidence {
  detection: number | null;
  label: number | null;
  mask_iou_pred: number | null;
}

export interface Appearance {
  mean_lab?: number[] | null;
  dominant_lab?: { lab: number[]; weight: number }[];
  lum_mean?: number | null;
  lum_std?: number | null;
}

export interface Provenance {
  source?: string;
  provider_id?: string;
  provider_version?: string;
  params_hash?: string;
  op_id?: string | null;
  prompt?: string | null;
  source_head_op?: number | null;
  source_image_hash?: string | null;
  proposal_id?: string | null;
  accepted_by?: string | null;
}

export interface Region {
  id: string;
  label: string | null;
  display_label?: string | null;
  custom?: boolean;
  stale?: boolean;
  status: string; // accepted | superseded | deleted | proposal ...
  scope?: string;
  character_id?: string | null;
  bbox: number[];
  confidence: Confidence;
  mask_blob: string;
  depth_rank?: number;
  visible?: boolean;
  derived_from?: string[];
  geometry_head_op?: number | null;
  appearance?: Appearance | null;
  provenance?: Provenance;
}

export interface Proposal {
  id: string;
  prompt: string | null;
  label: string | null;
  display_label?: string | null;
  status: string;
  scope?: string;
  character_id?: string | null;
  bbox: number[];
  confidence: Confidence;
  mask_blob: string;
  source_head_op?: number;
  source_sha256?: string;
  stale?: boolean;
  visible?: boolean;
  appearance?: Appearance | null;
  provenance?: Provenance;
}

export interface OpRecord {
  index: number;
  type: string;
  op_id?: string | null;
  parent_id?: string | null;
  region_id?: string | null;
  actor?: string;
  degraded?: boolean;
  degraded_reasons?: string[];
  confirm_degraded?: boolean;
  providers_used?: string[];
  catalogue_op?: string;
  params?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
  ts?: string;
}

export interface ProviderCapability {
  id: string;
  kind: string; // segment | inpaint | color | warp
  version?: string;
  licence_spdx?: string;
  license_spdx?: string;
  vram_estimate_mb?: number;
  status: string; // available | missing_weights | missing | unavailable
  reason?: string | null;
  env_var?: string;
  env_vars?: string[];
}

export interface InstallFileInfo {
  name: string;
  sha256: string;
  size: number;
}

export interface InstallRecord {
  provider_id: string;
  revision: string;
  revisions?: Record<string, string>;
  files: InstallFileInfo[];
  installed_at?: string;
}

export interface InstallResult {
  provider_id: string;
  path: string;
  files: InstallFileInfo[];
  revision: string;
}

export interface InstallStatus {
  installed: boolean;
  record: InstallRecord | null;
  path: string;
}

export interface Health {
  ok: boolean;
  engine_version?: string;
  schema_version?: number | string;
  workspace?: string;
}

export interface SourceInfo {
  blob?: string;
  sha256?: string;
  width?: number;
  height?: number;
  kind?: string;
  rights_note?: string;
}

export interface InspectProject {
  project?: string;
  project_dir?: string;
  project_id?: string;
  schema_version?: number;
  source: SourceInfo;
  characters?: { id: string; label: string; bbox: number[] }[];
  regions: Region[];
  proposals: Proposal[];
  proposals_count?: number;
  head_op: number;
  ops_count?: number;
}

export interface CurrentInfo {
  project?: string;
  head_op: number;
  source_sha256?: string;
  current_sha256?: string;
  size?: [number, number];
  width?: number;
  height?: number;
  kind?: string;
  ops_count?: number;
}

export interface OutsideDiff {
  pixels?: number;
  max_absdiff?: number;
  mean_absdiff?: number;
}

export interface AffectedBreakdown {
  requested_region_id?: string | null;
  mask_blob?: string | null; // requested region mask (CAS blob id)
  bbox?: number[] | null;
  affected_blob?: string | null; // expanded affected mask (CAS blob id)
  uncertainty_blob?: string | null; // holes / vacated class
  mask_pixels?: number | null; // requested
  affected_pixels?: number | null; // expanded (after feather)
  grown_px?: number | null;
  outside_diff?: OutsideDiff | null;
  holes_count?: number | null;
  vacated_count?: number | null;
}

/** Normalised preview result; missing bridge fields stay undefined/null. */
export interface PreviewResult {
  result_id: string;
  op_type: string;
  region_id: string;
  degraded: boolean;
  degraded_reasons: string[];
  confirm_degraded?: boolean;
  actor?: string;
  actual_provider?: string;
  provider?: string;
  preview_blob?: string | null;
  preview_path?: string | null;
  candidate_blob?: string | null;
  head_op?: number;
  affected: AffectedBreakdown;
  metrics: Record<string, unknown>;
  raw: Record<string, unknown>;
}

export interface AnalyseResult {
  project?: string;
  regions: Region[];
  proposals: Proposal[];
  warnings: string[];
  ml_analysis_performed: boolean;
  analysis_source?: string;
  provider?: string | null;
  provider_statuses?: Record<string, string>;
  head_op?: number;
  raw: Record<string, unknown>;
}

export interface ExportResult {
  path: string | null;
  out_path: string | null;
  sha256?: string | null;
  head_op?: number;
}

/* --------------------------------------------------------- pure helpers */

export function engineBaseUrl(env: Record<string, string | undefined>): string {
  const raw = env.VITE_ENGINE_URL?.trim();
  const base = raw ? raw : "http://127.0.0.1:8765";
  return base.replace(/\/+$/, "");
}

/** Parse a /rpc response body. Throws EngineError on any error shape. */
export function parseRpcBody(body: unknown): unknown {
  if (body && typeof body === "object") {
    const b = body as Record<string, unknown>;
    if ("error" in b && b.error && typeof b.error === "object") {
      const e = b.error as Record<string, unknown>;
      // dev_bridge puts the string code in error_code and a JSON-RPC int in code.
      const code = String(e.error_code ?? (typeof e.code === "string" ? e.code : "E_ERROR"));
      throw new EngineError(code, String(e.message ?? "engine error"));
    }
    if ("result" in b) {
      return unwrapToolError(b.result);
    }
    // Tolerate a bare tool dict (WorkspaceTools error shape).
    return unwrapToolError(body);
  }
  return body;
}

/** WorkspaceTools plain functions return {"error_code","message"} dicts. */
export function unwrapToolError(value: unknown): unknown {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const v = value as Record<string, unknown>;
    if (typeof v.error_code === "string" && "message" in v) {
      throw new EngineError(v.error_code, String(v.message ?? v.error_code));
    }
  }
  return value;
}

export function asRecord(v: unknown): Record<string, unknown> {
  return v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : {};
}

export function asList(v: unknown, ...keys: string[]): unknown[] {
  if (Array.isArray(v)) return v;
  const r = asRecord(v);
  for (const k of keys) {
    if (Array.isArray(r[k])) return r[k] as unknown[];
  }
  return [];
}

export function strList(v: unknown): string[] {
  if (!Array.isArray(v)) return [];
  return v.filter((x): x is string => typeof x === "string");
}

export function numOrNull(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/**
 * Turn a server-returned path into the workspace-relative form /file
 * expects. Absolute paths under the bridge workspace are relativised;
 * anything else is passed through unchanged (bridge must still confine it).
 */
export function workspaceRelative(path: string, workspace: string | null): string {
  if (!workspace) return path;
  const ws = workspace.replace(/\/+$/, "");
  if (path === ws) return ".";
  if (path.startsWith(ws + "/")) return path.slice(ws.length + 1);
  return path;
}

/**
 * CAS blob workspace path per store.py layout (<project>/blobs/<hh>/<rest>).
 * The current dev_bridge /file only serves real files, so blob ids do not
 * resolve directly; callers probe this candidate and fall back to bbox
 * outlines when neither candidate is served.
 */
export function casBlobWorkspacePath(project: string, blob: string): string | null {
  if (!/^[0-9a-f]{64}$/i.test(blob)) return null;
  const p = project.replace(/\/+$/, "");
  return `${p}/blobs/${blob.slice(0, 2)}/${blob.slice(2)}`;
}

export function normalizePreview(rawInput: unknown): PreviewResult {
  const raw = asRecord(rawInput);
  const metrics = asRecord(raw.metrics);
  const affectedRaw = asRecord(raw.affected);

  const reasonsRaw =
    metrics.degraded_reasons ?? metrics.reasons ?? affectedRaw.degraded_reasons ?? raw.degraded_reasons;
  const degraded =
    raw.degraded === true || metrics.degraded === true;

  const outsideRaw = affectedRaw.outside_diff ?? metrics.outside_diff ?? raw.outside_diff ?? null;
  let outside: OutsideDiff | null = null;
  if (typeof outsideRaw === "number") outside = { max_absdiff: outsideRaw };
  else if (outsideRaw && typeof outsideRaw === "object") {
    const o = outsideRaw as Record<string, unknown>;
    outside = {
      pixels: numOrNull(o.pixels) ?? undefined,
      max_absdiff: numOrNull(o.max_absdiff) ?? undefined,
      mean_absdiff: numOrNull(o.mean_absdiff) ?? undefined,
    };
  }

  const affected: AffectedBreakdown = {
    requested_region_id: (affectedRaw.requested_region_id as string) ?? (raw.region_id as string) ?? null,
    mask_blob: (affectedRaw.mask_blob as string) ?? null,
    bbox: Array.isArray(affectedRaw.bbox) ? (affectedRaw.bbox as number[]) : null,
    affected_blob: (affectedRaw.affected_blob as string) ?? (raw.affected_blob as string) ?? null,
    uncertainty_blob:
      (affectedRaw.uncertainty_blob as string) ?? (raw.uncertainty_blob as string) ?? null,
    mask_pixels: numOrNull(affectedRaw.mask_pixels ?? metrics.mask_pixels),
    affected_pixels: numOrNull(affectedRaw.affected_pixels ?? metrics.affected_pixels),
    grown_px: numOrNull(affectedRaw.grown_px),
    outside_diff: outside,
    holes_count: numOrNull(affectedRaw.holes_count ?? metrics.holes),
    vacated_count: numOrNull(affectedRaw.vacated_count),
  };

  return {
    result_id: String(raw.result_id ?? ""),
    op_type: String(raw.op_type ?? raw.type ?? ""),
    region_id: String(raw.region_id ?? affected.requested_region_id ?? ""),
    degraded,
    degraded_reasons: strList(reasonsRaw),
    confirm_degraded: raw.confirm_degraded === true,
    actor: typeof raw.actor === "string" ? raw.actor : undefined,
    actual_provider: (raw.actual_provider as string) ?? (raw.provider as string) ?? undefined,
    provider: (raw.provider as string) ?? (raw.actual_provider as string) ?? undefined,
    preview_blob: (raw.preview_blob as string) ?? null,
    preview_path: (raw.preview_path as string) ?? null,
    candidate_blob: (raw.candidate_blob as string) ?? null,
    head_op: numOrNull(raw.head_op) ?? undefined,
    affected,
    metrics,
    raw,
  };
}

/**
 * Human outside-diff line. Never claims 0 changed pixels unless the engine
 * reported max_absdiff === 0; never silently omits when unavailable.
 */
export function outsideDiffLine(od: OutsideDiff | null | undefined): string {
  if (!od || od.max_absdiff === undefined) {
    return "Pixels changed outside the affected area: unavailable (engine did not report outside-diff)";
  }
  if (od.max_absdiff === 0) {
    return "Pixels changed outside the affected area: 0";
  }
  const mean = od.mean_absdiff !== undefined ? `, mean diff ${od.mean_absdiff}` : "";
  const checked = od.pixels !== undefined ? ` (${od.pixels} px outside were checked)` : "";
  return `Pixels changed outside the affected area: max diff ${od.max_absdiff}${mean}${checked} — changed-pixel count unavailable`;
}

/* -------------------------------------------------------------- transport */

export interface EngineTransport {
  rpc(method: string, params: Record<string, unknown>): Promise<unknown>;
  upload(name: string, bytes: Uint8Array): Promise<{ path: string }>;
  fileUrl(path: string): string;
}

function bytesToBase64(bytes: Uint8Array): string {
  let bin = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    const sub = bytes.subarray(i, i + CHUNK);
    bin += String.fromCharCode(...sub);
  }
  return btoa(bin);
}

/**
 * Default base URL. Contract default is http://127.0.0.1:8765, but when the
 * page is served by the Vite dev/preview server the stdlib bridge sends no
 * CORS headers, so a cross-origin fetch would be blocked. In that case only,
 * fall back to the same-origin Vite proxy path (see vite.config.ts), which
 * forwards to the same default bridge address. An explicit VITE_ENGINE_URL
 * always wins verbatim.
 */
export function resolveDefaultBaseUrl(
  env: Record<string, string | undefined>,
  loc: { port?: string } | null,
): string {
  const fromEnv = env.VITE_ENGINE_URL?.trim();
  if (fromEnv) return fromEnv.replace(/\/+$/, "");
  if (loc && (loc.port === "5173" || loc.port === "4173")) return "/__bridge";
  return "http://127.0.0.1:8765";
}

export class DevBridgeTransport implements EngineTransport {
  readonly baseUrl: string;
  workspace: string | null = null;

  constructor(baseUrl?: string) {
    const loc = typeof window !== "undefined" ? window.location : null;
    this.baseUrl = (baseUrl ?? resolveDefaultBaseUrl(import.meta.env ?? {}, loc)).replace(/\/+$/, "");
  }

  async health(): Promise<Health> {
    const res = await fetch(`${this.baseUrl}/health`, { cache: "no-store" });
    if (!res.ok) throw new EngineError("E_BRIDGE", `bridge /health HTTP ${res.status}`);
    const body = await res.json();
    const h = asRecord(body);
    if (typeof h.workspace === "string") this.workspace = h.workspace;
    // dev_bridge reports {status:"ok"}; contract shape is {ok:true}.
    return {
      ...(h as unknown as Health),
      ok: h.ok === true || h.status === "ok",
    };
  }

  async rpc(method: string, params: Record<string, unknown>): Promise<unknown> {
    let res: Response;
    try {
      res = await fetch(`${this.baseUrl}/rpc`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ method, params }),
      });
    } catch (err) {
      throw new EngineError("E_BRIDGE_UNREACHABLE", `engine bridge unreachable at ${this.baseUrl}: ${String(err)}`);
    }
    const body = await res.json().catch(() => null);
    if (!res.ok && !(body && typeof body === "object" && "error" in (body as object))) {
      throw new EngineError("E_BRIDGE", `bridge /rpc HTTP ${res.status} for ${method}`);
    }
    return parseRpcBody(body);
  }

  async upload(name: string, bytes: Uint8Array): Promise<{ path: string }> {
    const res = await fetch(`${this.baseUrl}/upload`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ name, data_base64: bytesToBase64(bytes) }),
    });
    const body = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = asRecord(body);
      const hint = res.status === 404
        ? " — this bridge build has no /upload endpoint yet (spike lane); place the file in the workspace and use the workspace-path import instead"
        : "";
      throw new EngineError("E_UPLOAD", `upload failed (HTTP ${res.status})${hint}: ${JSON.stringify(msg)}`);
    }
    const p = asRecord(body).path;
    if (typeof p !== "string") throw new EngineError("E_UPLOAD", "upload response carried no path");
    return { path: p };
  }

  fileUrl(path: string): string {
    const rel = workspaceRelative(path, this.workspace);
    return `${this.baseUrl}/file?path=${encodeURIComponent(rel)}`;
  }
}

type TauriInvokeFn = (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;

function tauriGlobal(): { core?: { invoke?: TauriInvokeFn } } | undefined {
  const g = globalThis as { window?: { __TAURI__?: { core?: { invoke?: TauriInvokeFn } } } };
  return g.window?.__TAURI__;
}

export function hasTauriGlobal(): boolean {
  return tauriGlobal() !== undefined && tauriGlobal() !== null;
}

function globalTauriInvoke(): TauriInvokeFn | null {
  const inv = tauriGlobal()?.core?.invoke;
  return typeof inv === "function" ? inv : null;
}

/** Rust commands reject with "<E_CODE>: <message>"; preserve the code. */
export function normalizeTauriError(err: unknown): EngineError {
  if (err instanceof EngineError) return err;
  if (typeof err === "string") {
    const m = /^([A-Z][A-Z0-9_]*):\s*([\s\S]*)$/.exec(err);
    if (m) return new EngineError(m[1], m[2] || m[1]);
    return new EngineError("E_TAURI", err);
  }
  if (err && typeof err === "object") {
    const e = err as Record<string, unknown>;
    const code =
      (typeof e.error_code === "string" && e.error_code) ||
      (typeof e.code === "string" && e.code) ||
      "E_TAURI";
    return new EngineError(String(code), String(e.message ?? err));
  }
  return new EngineError("E_TAURI", String(err));
}

/**
 * Desktop transport over the Tauri shell: Rust supervisor forwards
 * whitelisted methods to the stdio sidecar. Invoke resolution order:
 * injected fn (tests) -> window.__TAURI__.core.invoke -> dynamic
 * import("@tauri-apps/api/core").
 */
export class TauriTransport implements EngineTransport {
  constructor(private readonly invokeFn?: TauriInvokeFn) {}

  private async invoke(cmd: string, args?: Record<string, unknown>): Promise<unknown> {
    try {
      const fn = this.invokeFn ?? globalTauriInvoke();
      if (fn) return await fn(cmd, args);
      const mod = await import("@tauri-apps/api/core");
      return await mod.invoke(cmd, args);
    } catch (err) {
      throw normalizeTauriError(err);
    }
  }

  async health(): Promise<Health> {
    const h = asRecord(parseRpcBody(await this.invoke("engine_handshake", {})));
    return {
      ok: true,
      engine_version: typeof h.engine_version === "string" ? h.engine_version : undefined,
      schema_version: (h.schema_version as number | string | undefined) ?? undefined,
      workspace: typeof h.workspace === "string" ? h.workspace : undefined,
    };
  }

  async rpc(method: string, params: Record<string, unknown>): Promise<unknown> {
    const raw = await this.invoke("engine_rpc", { method, params });
    return parseRpcBody(raw);
  }

  async upload(name: string, bytes: Uint8Array): Promise<{ path: string }> {
    const raw = await this.invoke("write_workspace_file", {
      rel: name,
      dataBase64: bytesToBase64(bytes),
    });
    if (typeof raw === "string") return { path: raw };
    const p = asRecord(raw).path;
    if (typeof p !== "string") throw new EngineError("E_UPLOAD", "upload response carried no path");
    return { path: p };
  }

  fileUrl(path: string): string {
    return `workspace://file/${encodeURI(path)}`;
  }
}

export function createDevTransport(): DevBridgeTransport {
  return new DevBridgeTransport();
}

export function createDefaultTransport(): EngineTransport {
  return hasTauriGlobal() ? new TauriTransport() : createDevTransport();
}

/* ----------------------------------------------------------------- client */

export class EngineClient {
  constructor(
    readonly transport: EngineTransport,
    private readonly devBridge: DevBridgeTransport | null,
  ) {}

  private async call(method: string, params: Record<string, unknown> = {}): Promise<unknown> {
    return this.transport.rpc(method, params);
  }

  async health(): Promise<Health> {
    if (this.devBridge) return this.devBridge.health();
    if (this.transport instanceof TauriTransport) return this.transport.health();
    throw new EngineError("E_BRIDGE", "health unavailable on this transport");
  }

  fileUrl(path: string): string {
    return this.transport.fileUrl(path);
  }

  upload(name: string, bytes: Uint8Array): Promise<{ path: string }> {
    return this.transport.upload(name, bytes);
  }

  async capabilities(): Promise<ProviderCapability[]> {
    const r = await this.call("capabilities", {});
    return asList(r, "capabilities", "providers") as ProviderCapability[];
  }

  /** Explicit pinned model download (can take minutes; no progress events). */
  async installProvider(providerId: string, confirmOpenrail = false): Promise<InstallResult> {
    const r = asRecord(await this.call("install_provider", {
      provider_id: providerId,
      confirm_openrail: confirmOpenrail,
    }));
    return {
      provider_id: typeof r.provider_id === "string" ? r.provider_id : providerId,
      path: typeof r.path === "string" ? r.path : "",
      files: asList(r.files) as InstallFileInfo[],
      revision: typeof r.revision === "string" ? r.revision : "",
    };
  }

  async installStatus(providerId: string): Promise<InstallStatus> {
    const r = asRecord(await this.call("install_status", { provider_id: providerId }));
    const record = r.record && typeof r.record === "object" ? (r.record as InstallRecord) : null;
    return {
      installed: r.installed === true,
      record,
      path: typeof r.path === "string" ? r.path : "",
    };
  }

  async inspectProject(project: string): Promise<InspectProject> {
    const r = asRecord(await this.call("inspect_project", { project }));
    return {
      ...(r as unknown as InspectProject),
      source: asRecord(r.source) as SourceInfo,
      regions: asList(r.regions) as Region[],
      proposals: asList(r.proposals) as Proposal[],
      head_op: numOrNull(r.head_op) ?? -1,
    };
  }

  async history(project: string): Promise<OpRecord[]> {
    const r = await this.call("history", { project });
    return asList(r, "ops", "history") as OpRecord[];
  }

  async listRegions(project: string): Promise<Region[]> {
    const r = await this.call("list_regions", { project });
    return asList(r, "regions") as Region[];
  }

  async currentInfo(project: string): Promise<CurrentInfo> {
    const r = asRecord(await this.call("current_info", { project }));
    return r as unknown as CurrentInfo;
  }

  async importImage(project: string, image: string, kind?: string): Promise<Record<string, unknown>> {
    return asRecord(await this.call("import_image", { project, image, ...(kind ? { kind } : {}) }));
  }

  async importManualMasks(project: string, masksJson: unknown): Promise<Record<string, unknown>> {
    return asRecord(await this.call("import_manual_masks", { project, masks_json: masksJson }));
  }

  async analyse(project: string, labels: string[], provider?: string, threshold?: number): Promise<AnalyseResult> {
    const r = asRecord(await this.call("analyse", {
      project,
      labels,
      ...(provider ? { provider } : {}),
      ...(threshold !== undefined ? { threshold } : {}),
    }));
    return {
      regions: asList(r.regions) as Region[],
      proposals: asList(r.proposals) as Proposal[],
      warnings: strList(r.warnings),
      ml_analysis_performed: r.ml_analysis_performed === true,
      analysis_source: typeof r.analysis_source === "string" ? r.analysis_source : undefined,
      provider: (r.provider as string) ?? null,
      provider_statuses: asRecord(r.provider_statuses) as Record<string, string>,
      head_op: numOrNull(r.head_op) ?? undefined,
      raw: r,
    };
  }

  async previewRecolour(p: {
    project: string; regionId: string; targetHex: string; strength?: number; featherPx?: number;
  }): Promise<PreviewResult> {
    const r = await this.call("preview_recolour", {
      project: p.project,
      selector: { region_id: p.regionId },
      target_hex: p.targetHex,
      ...(p.strength !== undefined ? { strength: p.strength } : {}),
      ...(p.featherPx !== undefined ? { feather_px: p.featherPx } : {}),
    });
    return normalizePreview(r);
  }

  async previewWarp(p: {
    project: string; regionId: string;
    anchor: { x: number; y: number }; tip: { x: number; y: number }; targetTip: { x: number; y: number };
    featherPx?: number;
  }): Promise<PreviewResult> {
    const r = await this.call("preview_warp", {
      project: p.project,
      selector: { region_id: p.regionId },
      anchor: p.anchor,
      tip: p.tip,
      target_tip: p.targetTip,
      ...(p.featherPx !== undefined ? { feather_px: p.featherPx } : {}),
    });
    return normalizePreview(r);
  }

  async previewFill(p: {
    project: string; regionId: string; provider?: string; featherPx?: number;
    prompt?: string; negativePrompt?: string; seed?: number; steps?: number; guidance?: number;
  }): Promise<PreviewResult> {
    const params: Record<string, unknown> = {
      project: p.project,
      selector: { region_id: p.regionId },
    };
    if (p.provider) params.provider = p.provider;
    if (p.featherPx !== undefined) params.feather_px = p.featherPx;
    if (p.prompt) params.prompt = p.prompt;
    if (p.negativePrompt) params.negative_prompt = p.negativePrompt;
    if (p.seed !== undefined) params.seed = p.seed;
    if (p.steps !== undefined) params.steps = p.steps;
    if (p.guidance !== undefined) params.guidance = p.guidance;
    return normalizePreview(await this.call("preview_fill", params));
  }

  async commitPreview(project: string, resultId: string, confirmDegraded: boolean): Promise<Record<string, unknown>> {
    return asRecord(await this.call("commit_preview", { project, result_id: resultId, confirm_degraded: confirmDegraded }));
  }

  async discardPreview(project: string, resultId: string): Promise<Record<string, unknown>> {
    return asRecord(await this.call("discard_preview", { project, result_id: resultId }));
  }

  async undo(project: string): Promise<number> {
    const r = asRecord(await this.call("undo", { project }));
    return numOrNull(r.head_op) ?? -1;
  }

  async redo(project: string): Promise<number> {
    const r = asRecord(await this.call("redo", { project }));
    return numOrNull(r.head_op) ?? -1;
  }

  async exportImage(project: string, outPath: string): Promise<ExportResult> {
    const r = asRecord(await this.call("export_image", { project, out_path: outPath }));
    return {
      path: typeof r.path === "string" ? r.path : null,
      out_path: typeof r.out_path === "string" ? r.out_path : null,
      sha256: typeof r.sha256 === "string" ? r.sha256 : null,
      head_op: numOrNull(r.head_op) ?? undefined,
    };
  }

  async createRegion(project: string, label: string, op: string, params: Record<string, unknown>): Promise<Region> {
    return asRecord(await this.call("create_region", { project, label, op, params })) as unknown as Region;
  }

  async applyMaskOp(project: string, regionId: string, op: string, params: Record<string, unknown>): Promise<Region> {
    return asRecord(await this.call("apply_mask_op", { project, region_id: regionId, op, params })) as unknown as Region;
  }

  async renameRegion(project: string, regionId: string, label: string): Promise<Region> {
    return asRecord(await this.call("rename_region", { project, region_id: regionId, label })) as unknown as Region;
  }

  async deleteRegion(project: string, regionId: string): Promise<Region> {
    return asRecord(await this.call("delete_region", { project, region_id: regionId })) as unknown as Region;
  }

  async duplicateRegion(project: string, regionId: string): Promise<Region> {
    return asRecord(await this.call("duplicate_region", { project, region_id: regionId })) as unknown as Region;
  }

  async setRegionVisible(project: string, regionId: string, visible: boolean): Promise<Region> {
    return asRecord(await this.call("set_region_visible", { project, region_id: regionId, visible })) as unknown as Region;
  }

  async acceptProposal(project: string, proposalId: string, label?: string): Promise<Region> {
    const r = asRecord(await this.call("accept_proposal", {
      project, proposal_id: proposalId, ...(label ? { label } : {}),
    }));
    return r as unknown as Region;
  }

  async revalidateRegion(project: string, regionId: string): Promise<Region> {
    return asRecord(await this.call("revalidate_region", { project, region_id: regionId })) as unknown as Region;
  }
}

export function createEngineClient(): EngineClient {
  if (hasTauriGlobal()) {
    return new EngineClient(new TauriTransport(), null);
  }
  const dev = createDevTransport();
  return new EngineClient(dev, dev);
}
