import { describe, expect, it, vi } from "vitest";
import {
  DevBridgeTransport,
  EngineError,
  casBlobWorkspacePath,
  resolveDefaultBaseUrl,
  type EngineTransport,
  TauriTransport,
  engineBaseUrl,
  normalizePreview,
  outsideDiffLine,
  parseRpcBody,
  workspaceRelative,
} from "./engine";

describe("parseRpcBody", () => {
  it("unwraps {result}", () => {
    expect(parseRpcBody({ result: { ok: 1 } })).toEqual({ ok: 1 });
  });
  it("throws EngineError on {error:{code,message}}", () => {
    try {
      parseRpcBody({ error: { code: "E_NO_TARGET", message: "nope" } });
      expect.unreachable();
    } catch (e) {
      expect(e).toBeInstanceOf(EngineError);
      expect((e as EngineError).code).toBe("E_NO_TARGET");
      expect((e as EngineError).message).toBe("nope");
    }
  });
  it("throws on bare WorkspaceTools error_code dict inside result", () => {
    expect(() => parseRpcBody({ result: { error_code: "E_INVALID_REGION", message: "bad mask" } })).toThrowError(
      expect.objectContaining({ code: "E_INVALID_REGION" }),
    );
  });
  it("passes lists through", () => {
    expect(parseRpcBody({ result: [1, 2] })).toEqual([1, 2]);
  });
});

describe("normalizePreview", () => {
  it("surfaces affected breakdown + outside_diff from metrics", () => {
    const p = normalizePreview({
      result_id: "r1",
      op_type: "warp",
      region_id: "reg1",
      degraded: true,
      preview_path: "/ws/proj/preview-r1.png",
      metrics: { degraded: true, mask_pixels: 100, affected_pixels: 140, holes: 12, outside_diff: { pixels: 900, max_absdiff: 0, mean_absdiff: 0 } },
      affected: { requested_region_id: "reg1", mask_blob: "mb", affected_blob: "ab", bbox: [0, 0, 5, 5] },
    });
    expect(p.degraded).toBe(true);
    expect(p.affected.mask_pixels).toBe(100);
    expect(p.affected.affected_pixels).toBe(140);
    expect(p.affected.holes_count).toBe(12);
    expect(p.affected.outside_diff?.max_absdiff).toBe(0);
    expect(outsideDiffLine(p.affected.outside_diff)).toContain("0");
  });
  it("missing outside_diff -> explicit unavailable, never 0", () => {
    const p = normalizePreview({ result_id: "r2", op_type: "color", region_id: "x", metrics: {} });
    expect(p.affected.outside_diff).toBeNull();
    expect(outsideDiffLine(p.affected.outside_diff)).toContain("unavailable");
  });
  it("degraded reasons from metrics.degraded_reasons", () => {
    const p = normalizePreview({ result_id: "r3", degraded: true, metrics: { degraded_reasons: ["holes filled"] } });
    expect(p.degraded_reasons).toEqual(["holes filled"]);
  });
});

describe("transport helpers", () => {
  it("engineBaseUrl defaults + trims", () => {
    expect(engineBaseUrl({})).toBe("http://127.0.0.1:8765");
    expect(engineBaseUrl({ VITE_ENGINE_URL: "http://h:1/" })).toBe("http://h:1");
  });
  it("workspaceRelative relativises under workspace only", () => {
    expect(workspaceRelative("/ws/proj/a.png", "/ws")).toBe("proj/a.png");
    expect(workspaceRelative("/elsewhere/a.png", "/ws")).toBe("/elsewhere/a.png");
    expect(workspaceRelative("rel/a.png", null)).toBe("rel/a.png");
  });
  it("DevBridgeTransport posts {method,params} and parses envelope", async () => {
    const fetchMock = vi.fn(async (..._args: unknown[]) =>
      new Response(JSON.stringify({ result: { head_op: 3 } }), { status: 200, headers: { "content-type": "application/json" } }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const t = new DevBridgeTransport("http://127.0.0.1:8765");
    const r = await t.rpc("undo", { project: "p" });
    expect(r).toEqual({ head_op: 3 });
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect(JSON.parse(String(init.body))).toEqual({ method: "undo", params: { project: "p" } });
    vi.unstubAllGlobals();
  });
  it("TauriTransport forwards rpc via mocked __TAURI__ invoke and unwraps {result}", async () => {
    const invoke = vi.fn(async (_cmd: string, _args?: Record<string, unknown>) => ({ result: { head_op: 3 } }));
    vi.stubGlobal("window", { __TAURI__: { core: { invoke } }, location: { port: "" } });
    const t: EngineTransport = new TauriTransport();
    const r = await t.rpc("undo", { project: "p" });
    expect(r).toEqual({ head_op: 3 });
    expect(invoke).toHaveBeenCalledWith("engine_rpc", { method: "undo", params: { project: "p" } });
    expect(t.fileUrl("proj/a b.png")).toBe("workspace://file/proj/a%20b.png");
    vi.unstubAllGlobals();
  });
  it("TauriTransport unwraps {error} envelope and preserves Rust rejection codes", async () => {
    const envInvoke = vi.fn(async () => ({ error: { code: "E_NO_TARGET", message: "gone" } }));
    const t1 = new TauriTransport(envInvoke);
    await expect(t1.rpc("current_info", { project: "p" })).rejects.toMatchObject({ code: "E_NO_TARGET", message: "gone" });
    const rejInvoke = vi.fn(async () => {
      throw "E_INVALID_PATH: escapes workspace";
    });
    const t2 = new TauriTransport(rejInvoke);
    await expect(t2.rpc("current_info", { project: "../x" })).rejects.toMatchObject({
      code: "E_INVALID_PATH",
      message: "escapes workspace",
    });
  });
  it("TauriTransport upload forwards rel+dataBase64 and maps string reply to {path}", async () => {
    const invoke = vi.fn(async (_cmd: string, _args?: Record<string, unknown>) => "uploads/pic.png");
    const t = new TauriTransport(invoke);
    const out = await t.upload("pic.png", new Uint8Array([104, 105]));
    expect(out).toEqual({ path: "uploads/pic.png" });
    expect(invoke).toHaveBeenCalledWith("write_workspace_file", { rel: "pic.png", dataBase64: "aGk=" });
  });
  it("createEngineClient selects Tauri when window.__TAURI__ present, else DevBridge", async () => {
    const { createEngineClient } = await import("./engine");
    vi.stubGlobal("window", { __TAURI__: { core: { invoke: vi.fn(async () => ({})) } }, location: { port: "" } });
    expect(createEngineClient().transport).toBeInstanceOf(TauriTransport);
    vi.unstubAllGlobals();
    expect(createEngineClient().transport).toBeInstanceOf(DevBridgeTransport);
  });
  it("prefers error_code over the JSON-RPC int code (dev_bridge envelope)", () => {
    try {
      parseRpcBody({ jsonrpc: "2.0", id: 1, error: { code: -32000, error_code: "E_NO_TARGET", message: "gone" } });
      expect.unreachable();
    } catch (e) {
      expect(e).toBeInstanceOf(EngineError);
      expect((e as EngineError).code).toBe("E_NO_TARGET");
    }
  });
  it("casBlobWorkspacePath follows store.py blobs/<hh>/<rest>", () => {
    const blob = "ab" + "cd".repeat(31);
    expect(casBlobWorkspacePath("projects/p", blob)).toBe(`projects/p/blobs/ab/${"cd".repeat(31)}`);
    expect(casBlobWorkspacePath("projects/p", "not-a-hash")).toBeNull();
  });
  it("resolveDefaultBaseUrl: env wins, vite ports proxy, else contract default", () => {
    expect(resolveDefaultBaseUrl({ VITE_ENGINE_URL: "http://x:9/" }, { port: "5173" })).toBe("http://x:9");
    expect(resolveDefaultBaseUrl({}, { port: "5173" })).toBe("/__bridge");
    expect(resolveDefaultBaseUrl({}, { port: "4173" })).toBe("/__bridge");
    expect(resolveDefaultBaseUrl({}, { port: "9999" })).toBe("http://127.0.0.1:8765");
    expect(resolveDefaultBaseUrl({}, null)).toBe("http://127.0.0.1:8765");
  });
  it("fileUrl relativises against health workspace", () => {
    const t = new DevBridgeTransport("http://b");
    t.workspace = "/wsroot";
    expect(t.fileUrl("/wsroot/proj/exports/a.png")).toBe("http://b/file?path=proj%2Fexports%2Fa.png");
  });
});
