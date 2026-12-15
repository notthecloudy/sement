import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Switch, Tabs } from "@heroui/react";
import {
  Bot,
  Brush,
  ChevronDown,
  Circle,
  Download,
  Eraser,
  Hand,
  History,
  Keyboard,
  Lasso,
  Maximize,
  MousePointer2,
  Pentagon,
  Redo2,
  Square,
  Undo2,
  User,
  X,
} from "lucide-react";
import {
  DevBridgeTransport,
  EngineError,
  casBlobWorkspacePath,
  createEngineClient,
  outsideDiffLine,
  type Health,
  type OpRecord,
  type PreviewResult,
  type Proposal,
  type ProviderCapability,
  type Region,
} from "./api/engine";
import {
  bboxContains,
  findLeftRightPairs,
  isValidHex,
  maskOverlapPixels,
  swapSideLabel,
  type LeftRightPair,
  type Pt,
} from "./lib/geometry";
import {
  SHORTCUT_HELP,
  TOOLS,
  clampBrushRadius,
  isTypingTarget,
  shortcutFor,
  toolDef,
  type MaskGestureCommit,
  type ToolId,
} from "./lib/tools";
import CanvasGL, { type BBoxOutline, type CanvasHandle, type CanvasOverlay } from "./components/CanvasGL";
import RegionsTab from "./components/RegionsTab";
import PropertiesTab, { type FillForm, type RecolourForm, type WarpForm } from "./components/PropertiesTab";
import ProvidersTab from "./components/ProvidersTab";
import HistoryDrawer from "./components/HistoryDrawer";
import PendingStrip from "./components/PendingStrip";
import Welcome, { type BridgeState } from "./components/Welcome";

const TOOL_ICONS: Record<ToolId, typeof Hand> = {
  hand: Hand,
  pick: MousePointer2,
  brush: Brush,
  eraser: Eraser,
  polygon: Pentagon,
  lasso: Lasso,
  rectangle: Square,
  ellipse: Circle,
};

interface BannerError { code: string; message: string }

async function fetchMaskPixels(url: string): Promise<Uint8ClampedArray | null> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const i = new Image();
    i.crossOrigin = "anonymous";
    i.onload = () => resolve(i);
    i.onerror = () => reject(new Error(`mask fetch failed: ${url}`));
    i.src = url;
  });
  const c = document.createElement("canvas");
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, c.width, c.height).data;
}

export default function App() {
  const client = useMemo(() => createEngineClient(), []);
  const [bridgeState, setBridgeState] = useState<BridgeState>("loading");
  const [health, setHealth] = useState<Health | null>(null);
  const [capabilities, setCapabilities] = useState<ProviderCapability[]>([]);
  const [error, setError] = useState<BannerError | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const [project, setProject] = useState("");
  const [regions, setRegions] = useState<Region[]>([]);
  const [proposals, setProposals] = useState<Proposal[]>([]);
  const [historyOps, setHistoryOps] = useState<OpRecord[]>([]);
  const [headOp, setHeadOp] = useState(-1);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [dims, setDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [kind, setKind] = useState("photo");

  const [activeRegionId, setActiveRegionId] = useState<string | null>(null);
  const [selectedProposalId, setSelectedProposalId] = useState<string | null>(null);
  const [fixProposalId, setFixProposalId] = useState<string | null>(null);
  const [tab, setTab] = useState("regions");
  const [tool, setTool] = useState<ToolId>("pick");
  const [tempHand, setTempHand] = useState(false);
  const [brushRadius, setBrushRadius] = useState(8);
  const [newRegionLabel, setNewRegionLabel] = useState("");
  const [cursorPt, setCursorPt] = useState<Pt | null>(null);
  const [zoomLevel, setZoomLevel] = useState(1);

  const [pending, setPending] = useState<PreviewResult | null>(null);
  const [confirmDegraded, setConfirmDegraded] = useState(false);
  const [compareOn, setCompareOn] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(true);
  const [helpOpen, setHelpOpen] = useState(false);
  const [exportPath, setExportPath] = useState("");
  const [analyseLabels, setAnalyseLabels] = useState("");
  const [pairMaskInfo, setPairMaskInfo] = useState<Record<string, string>>({});
  const [failedOverlays, setFailedOverlays] = useState<string[]>([]);
  const [resolvedMaskUrls, setResolvedMaskUrls] = useState<Record<string, string>>({});
  const [externalChange, setExternalChange] = useState<number | null>(null);

  const canvasHandleRef = useRef<CanvasHandle>(null);
  const knownHeadRef = useRef(-1);
  const gestureActiveRef = useRef(false);
  const pendingRef = useRef<PreviewResult | null>(null);
  const busyRef = useRef(false);

  pendingRef.current = pending;
  busyRef.current = busy !== null;

  const showError = useCallback((e: unknown) => {
    if (e instanceof EngineError) setError({ code: e.code, message: e.message });
    else setError({ code: "E_FRONTEND", message: e instanceof Error ? e.message : String(e) });
  }, []);

  const attempt = useCallback(async <T,>(label: string, fn: () => Promise<T>): Promise<T | null> => {
    setBusy(label);
    try {
      return await fn();
    } catch (e) {
      showError(e);
      return null;
    } finally {
      setBusy(null);
    }
  }, [showError]);

  /* ------------------------------------------------------------ bridge */
  const connect = useCallback(async () => {
    setBridgeState("loading");
    try {
      const h = await client.health();
      setHealth(h);
      setBridgeState("online");
      const caps = await client.capabilities().catch(() => []);
      setCapabilities(caps);
    } catch (e) {
      setBridgeState("offline");
      setHealth(null);
      showError(e);
    }
  }, [client, showError]);

  useEffect(() => { void connect(); }, [connect]);

  /* ------------------------------------------------------------ loading */
  const loadCurrentImage = useCallback(async (proj: string) => {
    const exp = await client.exportImage(proj, "exports/editor-current.png");
    const path = exp.path ?? exp.out_path;
    if (!path) throw new EngineError("E_NO_TARGET", "export_image returned no path for the current image");
    setImageUrl(`${client.fileUrl(path)}${client.fileUrl(path).includes("?") ? "&" : "?"}v=${Date.now()}`);
  }, [client]);

  const refreshProject = useCallback(async (proj: string, opts: { image?: boolean } = {}) => {
    const inspect = await client.inspectProject(proj);
    setProposals(inspect.proposals);
    const listed = await client.listRegions(proj).catch(() => null);
    setRegions(listed && listed.length ? listed : inspect.regions);
    const info = await client.currentInfo(proj).catch(() => null);
    const w = info?.width ?? info?.size?.[0] ?? inspect.source.width ?? 0;
    const h = info?.height ?? info?.size?.[1] ?? inspect.source.height ?? 0;
    setDims({ w, h });
    if (info?.kind) setKind(info.kind);
    else if (inspect.source.kind) setKind(inspect.source.kind);
    const head = info?.head_op ?? inspect.head_op;
    setHeadOp(head);
    knownHeadRef.current = head;
    const hist = await client.history(proj).catch(() => [] as OpRecord[]);
    setHistoryOps(Array.isArray(hist) ? hist : []);
    if (opts.image !== false) await loadCurrentImage(proj);
    return inspect;
  }, [client, loadCurrentImage]);

  const openProject = useCallback(async (path: string) => {
    const ok = await attempt("Opening project…", async () => {
      setProject(path);
      setExportPath(`exports/${path.split("/").filter(Boolean).pop() ?? "project"}-export.png`);
      setActiveRegionId(null);
      setSelectedProposalId(null);
      setFixProposalId(null);
      setPending(null);
      setCompareOn(false);
      setExternalChange(null);
      setFailedOverlays([]);
      await refreshProject(path);
      return true;
    });
    if (ok) setNotice(`Opened project “${path}”.`);
  }, [attempt, refreshProject]);

  const createProject = useCallback(async (path: string, k: string, file: File) => {
    await attempt("Uploading + creating project…", async () => {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const up = await client.upload(file.name, bytes);
      await client.importImage(path, up.path, k);
      setProject(path);
      setExportPath(`exports/${path.split("/").filter(Boolean).pop() ?? "project"}-export.png`);
      await refreshProject(path);
      setNotice(`Created project “${path}” from ${file.name} and opened it.`);
    });
  }, [attempt, client, refreshProject]);

  /* --------------------------------------------------------- derived */
  const activeRegion = useMemo(
    () => regions.find((r) => r.id === activeRegionId && r.status === "accepted") ?? null,
    [regions, activeRegionId],
  );
  const selectedProposal = useMemo(
    () => proposals.find((p) => p.id === selectedProposalId && p.status === "proposal") ?? null,
    [proposals, selectedProposalId],
  );
  const segmentCap = capabilities.find((c) => c.id === "grounding-sam");
  const segmentAvailable = segmentCap?.status === "available";

  const pairItems = useMemo(() => {
    const items: { id: string; label: string | null; bbox: number[] }[] = [];
    for (const r of regions.filter((r) => r.status === "accepted")) items.push({ id: r.id, label: r.label, bbox: r.bbox });
    for (const p of proposals.filter((p) => p.status === "proposal")) items.push({ id: p.id, label: p.display_label ?? p.prompt, bbox: p.bbox });
    return items;
  }, [regions, proposals]);
  const pairs = useMemo(() => findLeftRightPairs(pairItems), [pairItems]);

  // Overlay specs carry the CAS blob id; the bridge /file route serves real
  // files only, so URLs are probed (blob id, then CAS layout path) below and
  // unresolved overlays degrade to labelled bbox outlines on the canvas.
  const overlaySpecs = useMemo(() => {
    const out: { id: string; kind: CanvasOverlay["kind"]; blob: string }[] = [];
    if (activeRegion && activeRegion.visible !== false) {
      out.push({ id: `region:${activeRegion.id}`, kind: "accepted", blob: activeRegion.mask_blob });
    }
    if (selectedProposal) {
      out.push({ id: `proposal:${selectedProposal.id}`, kind: "proposal", blob: selectedProposal.mask_blob });
    }
    if (pending) {
      if (pending.affected.affected_blob) {
        out.push({ id: `affected:${pending.result_id}`, kind: "affected", blob: pending.affected.affected_blob });
      }
      if (pending.affected.uncertainty_blob) {
        out.push({ id: `uncertainty:${pending.result_id}`, kind: "uncertainty", blob: pending.affected.uncertainty_blob });
      }
    }
    return out;
  }, [activeRegion, selectedProposal, pending]);

  const maskUrlCandidates = useCallback((blob: string): string[] => {
    // CAS layout path first (served by /file today on dev_bridge builds);
    // bare blob id second (in case a bridge build resolves CAS ids directly).
    const urls: string[] = [];
    const cas = project ? casBlobWorkspacePath(project, blob) : null;
    if (cas) urls.push(client.fileUrl(cas));
    urls.push(client.fileUrl(blob));
    return urls;
  }, [client, project]);

  useEffect(() => {
    let cancelled = false;
    for (const spec of overlaySpecs) {
      if (resolvedMaskUrls[spec.id] || failedOverlays.includes(spec.id)) continue;
      void (async () => {
        for (const url of maskUrlCandidates(spec.blob)) {
          try {
            const res = await fetch(url, { cache: "no-store" });
            // /file errors are non-200 JSON; a 200 here is a real file
            // (CAS blobs serve as application/octet-stream — no extension).
            if (res.ok) {
              if (!cancelled) setResolvedMaskUrls((prev) => ({ ...prev, [spec.id]: url }));
              return;
            }
          } catch { /* try next candidate */ }
        }
        if (!cancelled) {
          setFailedOverlays((prev) => (prev.includes(spec.id) ? prev : [...prev, spec.id]));
        }
      })();
    }
    return () => { cancelled = true; };
    // resolvedMaskUrls/failedOverlays reads are intentional guards, not triggers
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [overlaySpecs, maskUrlCandidates]);

  // Only probed-and-resolved URLs reach the canvas; unresolved specs are
  // still probing (shown as nothing yet), failed specs degrade to bbox
  // outlines via bboxOutlines. This avoids a fail-fast race where the
  // canvas would reject the not-yet-probed primary URL.
  const overlays = useMemo<CanvasOverlay[]>(
    () => overlaySpecs
      .filter((s) => resolvedMaskUrls[s.id] && !failedOverlays.includes(s.id))
      .map((s) => ({ id: s.id, kind: s.kind, url: resolvedMaskUrls[s.id] })),
    [overlaySpecs, failedOverlays, resolvedMaskUrls],
  );

  const bboxOutlines = useMemo<BBoxOutline[]>(() => {
    const out: BBoxOutline[] = [];
    for (const o of overlaySpecs) {
      if (!failedOverlays.includes(o.id)) continue;
      if (o.kind === "accepted" && activeRegion) out.push({ bbox: activeRegion.bbox, kind: o.kind, label: activeRegion.label ?? activeRegion.id });
      if (o.kind === "proposal" && selectedProposal) out.push({ bbox: selectedProposal.bbox, kind: o.kind, label: selectedProposal.display_label ?? selectedProposal.prompt ?? selectedProposal.id });
      if ((o.kind === "affected" || o.kind === "uncertainty") && pending?.affected.bbox) {
        out.push({ bbox: pending.affected.bbox, kind: o.kind, label: o.kind });
      }
    }
    return out;
  }, [overlaySpecs, failedOverlays, activeRegion, selectedProposal, pending]);

  const onOverlayFail = useCallback((id: string) => {
    setFailedOverlays((prev) => (prev.includes(id) ? prev : [...prev, id]));
  }, []);

  const previewImageUrl = useMemo(() => {
    if (!pending) return null;
    const p = pending.preview_path ?? pending.preview_blob;
    return p ? client.fileUrl(p) : null;
  }, [pending, client]);

  const lastOp = historyOps[historyOps.length - 1];
  const lastActor = lastOp?.actor ?? "user";
  const providerSummary = `${capabilities.filter((c) => c.status === "available").length}/${capabilities.length}`;

  /* --------------------------------------------------------- mutations */
  const commitGesture = useCallback(async (c: MaskGestureCommit) => {
    if (!project) return;
    if (fixProposalId) {
      const pid = fixProposalId;
      await attempt("Fixing proposal mask…", async () => {
        const accepted = await client.acceptProposal(project, pid);
        try {
          const corrected = await client.applyMaskOp(project, accepted.id, c.op, c.params);
          await client.deleteRegion(project, accepted.id).catch(() => undefined);
          setFixProposalId(null);
          await refreshProject(project, { image: false });
          setActiveRegionId(corrected.id);
          setNotice("Proposal accepted, correction applied, uncorrected copy deleted.");
        } catch (e) {
          await refreshProject(project, { image: false }).catch(() => undefined);
          throw e;
        }
      });
      return;
    }
    if (activeRegion) {
      await attempt("Applying mask op…", async () => {
        const res = await client.applyMaskOp(project, activeRegion.id, c.op, c.params);
        await refreshProject(project, { image: false });
        if (res?.id) setActiveRegionId(res.id);
        setNotice(`Mask op ${c.op} applied to “${activeRegion.label ?? activeRegion.id}” (new derived region selected).`);
      });
      return;
    }
    const label = newRegionLabel.trim();
    if (!label) {
      setError({ code: "E_NO_TARGET", message: "No active region selected and no new-region label given. Select an accepted region, or type a label in the tool rail, then draw again." });
      return;
    }
    await attempt("Creating region…", async () => {
      const res = await client.createRegion(project, label, c.op, c.params);
      await refreshProject(project, { image: false });
      if (res?.id) setActiveRegionId(res.id);
      setNotice(`Created region “${label}” via ${c.op}.`);
    });
  }, [project, fixProposalId, activeRegion, newRegionLabel, attempt, client, refreshProject]);

  const handlePick = useCallback((pt: Pt) => {
    const hits = regions.filter((r) => r.status === "accepted" && r.visible !== false && bboxContains(r.bbox, pt[0], pt[1]));
    if (!hits.length) {
      setNotice(`No accepted region bbox contains (${Math.floor(pt[0])}, ${Math.floor(pt[1])}).`);
      return;
    }
    hits.sort((a, b) => {
      const area = (r: Region) => Math.max(0, r.bbox[2] - r.bbox[0]) * Math.max(0, r.bbox[3] - r.bbox[1]);
      return area(a) - area(b);
    });
    setActiveRegionId(hits[0].id);
    setNotice(`Selected “${hits[0].display_label ?? hits[0].label ?? hits[0].id}” by pick.`);
  }, [regions]);

  const regionAction = useCallback(async (label: string, fn: () => Promise<Region | unknown>, selectId?: (r: Region) => string | undefined) => {
    if (!project) return;
    await attempt(label, async () => {
      const res = await fn();
      await refreshProject(project, { image: false });
      const id = selectId?.(res as Region);
      if (id) setActiveRegionId(id);
    });
  }, [project, attempt, client, refreshProject]);

  const doUndo = useCallback(async () => {
    if (!project) return;
    if (pendingRef.current) { setNotice("Keep or discard the pending preview before undo/redo — head changes would stale it."); return; }
    await attempt("Undoing…", async () => {
      await client.undo(project);
      await refreshProject(project);
      setNotice("Undone one op.");
    });
  }, [project, attempt, client, refreshProject]);

  const doRedo = useCallback(async () => {
    if (!project) return;
    if (pendingRef.current) { setNotice("Keep or discard the pending preview before undo/redo — head changes would stale it."); return; }
    await attempt("Redoing…", async () => {
      await client.redo(project);
      await refreshProject(project);
      setNotice("Redone one op.");
    });
  }, [project, attempt, client, refreshProject]);

  const stepHistoryTo = useCallback(async (index: number) => {
    if (!project || busyRef.current) return;
    if (pendingRef.current) { setNotice("Keep or discard the pending preview before stepping history."); return; }
    const from = knownHeadRef.current;
    if (index === from) return;
    await attempt(`Stepping history to #${index}…`, async () => {
      let guard = 0;
      if (index < from) {
        for (let i = from; i > index && guard < 200; i--, guard++) await client.undo(project);
      } else {
        for (let i = from; i < index && guard < 200; i++, guard++) await client.redo(project);
      }
      await refreshProject(project);
      setNotice(`History stepped to op #${index}.`);
    });
  }, [project, attempt, client, refreshProject]);

  const doKeep = useCallback(async () => {
    const p = pendingRef.current;
    if (!p || !project) return;
    if (p.degraded && !confirmDegraded) {
      setError({ code: "E_DEGRADED_CONFIRM_REQUIRED", message: "Tick “I understand this preview is degraded” in the pending strip before keeping." });
      return;
    }
    await attempt("Committing preview…", async () => {
      await client.commitPreview(project, p.result_id, confirmDegraded);
      setPending(null);
      setConfirmDegraded(false);
      setCompareOn(false);
      await refreshProject(project);
      setNotice(`Kept ${p.op_type} preview (${p.result_id.slice(0, 8)}…).`);
    });
  }, [project, confirmDegraded, attempt, client, refreshProject]);

  const doDiscard = useCallback(async () => {
    const p = pendingRef.current;
    if (!p || !project) return;
    await attempt("Discarding preview…", async () => {
      await client.discardPreview(project, p.result_id);
      setPending(null);
      setConfirmDegraded(false);
      setCompareOn(false);
      setNotice("Pending preview discarded. Nothing was committed.");
    });
  }, [project, attempt, client]);

  const runPreview = useCallback(async (label: string, fn: () => Promise<PreviewResult>) => {
    if (!project || !activeRegion) return;
    if (pendingRef.current) { setNotice("A preview is already pending — keep or discard it first (single commit point)."); return; }
    const id = activeRegion.id;
    const res = await attempt(label, fn);
    if (res) {
      setPending(res);
      setConfirmDegraded(false);
      setCompareOn(false);
      setNotice(res.degraded ? "Degraded preview ready — read the reasons in the strip below." : "Preview ready — compare, then Keep or Discard.");
      void id;
    }
  }, [project, activeRegion, attempt]);

  const onRunRecolour = useCallback((f: RecolourForm) => {
    if (!activeRegion) return;
    void runPreview("Running recolour preview…", () =>
      client.previewRecolour({ project, regionId: activeRegion.id, targetHex: f.hex, strength: f.strength }));
  }, [activeRegion, project, client, runPreview]);

  const onRunWarp = useCallback((f: WarpForm) => {
    if (!activeRegion) return;
    void runPreview("Running warp preview…", () =>
      client.previewWarp({
        project, regionId: activeRegion.id,
        anchor: { x: Number(f.anchorX), y: Number(f.anchorY) },
        tip: { x: Number(f.tipX), y: Number(f.tipY) },
        targetTip: { x: Number(f.targetX), y: Number(f.targetY) },
      }));
  }, [activeRegion, project, client, runPreview]);

  const onRunFill = useCallback((f: FillForm) => {
    if (!activeRegion) return;
    const seed = f.seed.trim() === "" ? undefined : Number.parseInt(f.seed, 10);
    void runPreview("Running fill preview…", () =>
      client.previewFill({
        project, regionId: activeRegion.id,
        provider: f.provider === "classical-telea" ? undefined : f.provider,
        prompt: f.provider === "sd-inpaint" && f.prompt.trim() ? f.prompt : undefined,
        seed: f.provider === "sd-inpaint" && seed !== undefined && Number.isFinite(seed) ? seed : undefined,
      }));
  }, [activeRegion, project, client, runPreview]);

  const doExport = useCallback(async () => {
    if (!project || !exportPath.trim()) return;
    await attempt("Exporting…", async () => {
      const r = await client.exportImage(project, exportPath.trim());
      setNotice(`Exported to ${r.path ?? r.out_path ?? exportPath} (sha256 ${(r.sha256 ?? "").slice(0, 16)}…).`);
    });
  }, [project, exportPath, attempt, client]);

  const onRunAnalyse = useCallback(async () => {
    if (!project) return;
    const labels = analyseLabels.split(",").map((s) => s.trim()).filter(Boolean);
    if (!labels.length) return;
    await attempt("Running analyse…", async () => {
      const res = await client.analyse(project, labels, "grounding-sam");
      await refreshProject(project, { image: false });
      if (res.warnings.length) setNotice(`Analyse: ${res.warnings.join(" · ")}`);
      else setNotice(`Analyse complete: ${res.proposals.length} proposal(s) in Suggested parts.`);
      if (!res.ml_analysis_performed) setError({ code: "E_PROVIDER_MISSING", message: "ML analysis was not performed — see warnings in the notice line / Providers tab." });
    });
  }, [project, analyseLabels, attempt, client, refreshProject]);

  const onSwapPair = useCallback(async (left: Region, right: Region) => {
    const ll = left.label ?? "";
    const rr = right.label ?? "";
    await attempt("Swapping labels…", async () => {
      await client.renameRegion(project, left.id, swapSideLabel(ll));
      await refreshProject(project, { image: false });
      await client.renameRegion(project, right.id, swapSideLabel(rr));
      await refreshProject(project, { image: false });
      setNotice(`Swapped labels: “${ll}” ↔ “${rr}”.`);
    });
  }, [project, attempt, client, refreshProject]);

  const onCheckPairMasks = useCallback(async (pair: LeftRightPair) => {
    const lookup = (id: string) =>
      regions.find((r) => r.id === id) ?? proposals.find((p) => p.id === id);
    const a = lookup(pair.left.id);
    const b = lookup(pair.right.id);
    if (!a || !b) return;
    const fetchMask = async (blob: string) => {
      let lastErr: unknown = null;
      for (const url of maskUrlCandidates(blob)) {
        try { return await fetchMaskPixels(url); } catch (e) { lastErr = e; }
      }
      throw lastErr ?? new Error("mask fetch failed");
    };
    await attempt("Fetching pair masks…", async () => {
      try {
        const [pa, pb] = await Promise.all([fetchMask(a.mask_blob), fetchMask(b.mask_blob)]);
        if (!pa || !pb) throw new Error("mask pixels unavailable");
        const overlap = maskOverlapPixels(pa, pb);
        setPairMaskInfo((prev) => ({
          ...prev,
          [pair.base]: overlap >= 0
            ? `Mask overlap (fetched via /file): ${overlap.toLocaleString()} px shared by both masks.`
            : `Mask overlap unavailable: mask shapes differ (${pa.length / 4} vs ${pb.length / 4} px).`,
        }));
      } catch {
        setPairMaskInfo((prev) => ({
          ...prev,
          [pair.base]: "Mask overlap unavailable: mask files could not be fetched via /file (blob ids may not be file-served by this bridge build). Box overlap above is the fallback evidence.",
        }));
      }
    });
  }, [attempt, client, regions, proposals, maskUrlCandidates]);

  const createProjectFromPath = useCallback(async (path: string, k: string, imagePath: string) => {
    await attempt("Creating project from workspace image…", async () => {
      await client.importImage(path, imagePath, k);
      setProject(path);
      setExportPath(`exports/${path.split("/").filter(Boolean).pop() ?? "project"}-export.png`);
      await refreshProject(path);
      setNotice(`Created project “${path}” from workspace image “${imagePath}”.`);
    });
  }, [attempt, client, refreshProject]);

  const onImportMaskPath = useCallback(async (masksPath: string) => {
    if (!project) return;
    await attempt("Importing manual masks…", async () => {
      await client.importManualMasks(project, masksPath);
      await refreshProject(project, { image: false });
      setNotice(`Imported manual masks from “${masksPath}”.`);
    });
  }, [project, attempt, client, refreshProject]);

  const onImportMask = useCallback(async (label: string, file: File) => {
    if (!project) return;
    await attempt("Uploading + importing mask…", async () => {
      const up = await client.upload(file.name, new Uint8Array(await file.arrayBuffer()));
      await client.importManualMasks(project, [{ label, mask: up.path }]);
      await refreshProject(project, { image: false });
      setNotice(`Imported manual mask “${label}”.`);
    });
  }, [project, attempt, client, refreshProject]);

  /* ---------------------------------------------- external change poll */
  useEffect(() => {
    if (!project || bridgeState !== "online") return;
    const t = window.setInterval(async () => {
      if (gestureActiveRef.current || pendingRef.current || busyRef.current) return;
      try {
        const info = await client.currentInfo(project);
        if (info.head_op !== knownHeadRef.current) {
          setExternalChange(info.head_op);
        }
      } catch { /* transient; next tick retries */ }
    }, 15000);
    return () => window.clearInterval(t);
  }, [project, bridgeState, client]);

  const reloadAfterExternal = useCallback(async () => {
    if (!project) return;
    if (pendingRef.current) {
      await attempt("Discarding preview + reloading…", async () => {
        await client.discardPreview(project, pendingRef.current!.result_id).catch(() => undefined);
        setPending(null);
        setConfirmDegraded(false);
        setCompareOn(false);
        setExternalChange(null);
        await refreshProject(project);
      });
      return;
    }
    await attempt("Reloading project…", async () => {
      setExternalChange(null);
      await refreshProject(project);
      setNotice("Project reloaded from disk (external change accepted).");
    });
  }, [project, attempt, client, refreshProject]);

  /* ------------------------------------------------------------ keyboard */
  useEffect(() => {
    const onDown = (e: KeyboardEvent) => {
      if (isTypingTarget(e.target)) return;
      const target = e.target as HTMLElement | null;
      const onButton = target?.tagName === "BUTTON" || target?.tagName === "A";
      if (e.key === "Escape") {
        if (gestureActiveRef.current) return; // canvas consumes Esc for gestures
        if (pendingRef.current) { void doDiscard(); return; }
        if (fixProposalId) { setFixProposalId(null); return; }
        if (helpOpen) { setHelpOpen(false); return; }
        return;
      }
      if (e.key === " " && !onButton) {
        e.preventDefault();
        setTempHand(true);
        return;
      }
      const action = shortcutFor(e);
      switch (action.type) {
        case "tool": setTool(action.tool); break;
        case "undo": e.preventDefault(); void doUndo(); break;
        case "redo": e.preventDefault(); void doRedo(); break;
        case "keepPreview": e.preventDefault(); void doKeep(); break;
        case "radius": setBrushRadius((r) => clampBrushRadius(r + action.delta)); break;
        default: break;
      }
    };
    const onUp = (e: KeyboardEvent) => {
      if (e.key === " ") setTempHand(false);
    };
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
    };
  });

  const isFormValidHex = true; // validated inside PropertiesTab
  void isFormValidHex;
  void isValidHex;

  /* -------------------------------------------------------------- render */
  const projectName = project ? project.split("/").filter(Boolean).pop() ?? project : "no project open";
  const outsideStatus = pending
    ? pending.affected.outside_diff?.max_absdiff === 0
      ? "outside-diff: 0 changed px"
      : outsideDiffLine(pending.affected.outside_diff)
    : "outside-diff: no pending preview";

  return (
    <div data-theme="dark" className="flex h-full min-w-[900px] flex-col bg-[#0e1013] text-[#eef0f4]">
      {/* ------------------------------------------------------ top bar */}
      <header className="flex h-12 shrink-0 items-center gap-2 border-b border-[#2a2f39] bg-[#16191f] px-3">
        <span className="font-display text-sm font-bold tracking-tight">sement</span>
        <span className="max-w-[260px] truncate font-mono2 text-xs text-[#c3c9d4]" title={project || undefined}>
          {projectName}{project && <span className="text-[#9aa3b2]"> · head #{headOp}</span>}
        </span>

        <div className="mx-1 h-6 w-px bg-[#2a2f39]" aria-hidden />

        <span title={pending ? "Keep or discard the pending preview first" : "Undo (Ctrl+Z)"}>
          <Button size="sm" className="h-8 px-2 text-xs" variant="secondary" isDisabled={!project || !!busy || !!pending}
            onPress={() => void doUndo()} aria-label="Undo (Ctrl+Z)">
            <Undo2 size={14} aria-hidden /> Undo
          </Button>
        </span>
        <span title={pending ? "Keep or discard the pending preview first" : "Redo (Ctrl+Y)"}>
          <Button size="sm" className="h-8 px-2 text-xs" variant="secondary" isDisabled={!project || !!busy || !!pending}
            onPress={() => void doRedo()} aria-label="Redo (Ctrl+Y)">
            <Redo2 size={14} aria-hidden /> Redo
          </Button>
        </span>

        <Switch aria-label="Compare pending preview" isSelected={compareOn} isDisabled={!pending}
          onChange={(v) => setCompareOn(v)}>
          <Switch.Content>
            <Switch.Control><Switch.Thumb /></Switch.Control>
            <span className="ml-1.5 text-xs">Compare</span>
          </Switch.Content>
        </Switch>
        {!pending && <span className="text-[10px] text-[#9aa3b2]">compare needs a pending preview</span>}

        <div className="mx-1 h-6 w-px bg-[#2a2f39]" aria-hidden />

        <span title="Export current image to the path set in Properties (default exports/<project>-export.png)">
          <Button size="sm" className="h-8 px-2 text-xs" variant="secondary" isDisabled={!project || !!busy}
            onPress={() => void doExport()} aria-label="Export current image">
            <Download size={14} aria-hidden /> Export
          </Button>
        </span>

        <div className="flex-1" />

        <span className="inline-flex items-center gap-1.5 rounded-full border border-[#2a2f39] bg-[#1c2027] px-2.5 py-1 text-[11px] text-[#c3c9d4]"
          title={lastOp ? `Last committed op #${lastOp.index} ${lastOp.type} by ${lastActor}` : "Agent presence from op history"}>
          {lastActor !== "user" ? <Bot size={13} className="text-[#6cb2f5]" aria-hidden /> : <User size={13} aria-hidden />}
          Agent: <strong className="text-[#eef0f4]">{lastActor}</strong>
        </span>
        <button type="button" disabled={!project} onClick={() => setTab("providers")}
          title={project ? "Open Providers tab" : "Open a project to view providers"}
          className="inline-flex items-center gap-1.5 rounded-full border border-[#2a2f39] bg-[#1c2027] px-2.5 py-1 text-[11px] text-[#c3c9d4] disabled:opacity-50">
          Providers <span className="font-mono2 text-[#eef0f4]">{providerSummary}</span>
        </button>
        <button type="button" onClick={() => setHelpOpen((v) => !v)} aria-pressed={helpOpen}
          className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[#2a2f39] bg-[#1c2027] text-[#c3c9d4]"
          aria-label="Keyboard shortcuts" title="Keyboard shortcuts">
          <Keyboard size={15} aria-hidden />
        </button>
        <span className={`inline-flex items-center gap-1.5 font-mono2 text-[11px] ${bridgeState === "online" ? "text-[#4cc38a]" : bridgeState === "loading" ? "text-[#ffb224]" : "text-[#ff6369]"}`} role="status">
          {bridgeState === "online" ? "●" : "○"} {bridgeState === "online" ? "bridge online" : bridgeState}
        </span>
      </header>

      {/* --------------------------------------------------------- banners */}
      {error && (
        <div className="flex shrink-0 items-start gap-2 border-b border-[#ff6369]/60 bg-[#ff6369]/10 px-3 py-2" role="alert">
          <p className="min-w-0 flex-1 text-xs text-[#eef0f4]">
            <span className="font-mono2 font-semibold text-[#ff6369]">{error.code}</span> — {error.message}
          </p>
          <button type="button" onClick={() => setError(null)} aria-label="Dismiss error" className="shrink-0 rounded p-0.5 text-[#c3c9d4] hover:text-white"><X size={14} /></button>
        </div>
      )}
      {notice && bridgeState === "online" && (
        <div className="flex shrink-0 items-start gap-2 border-b border-[#2a2f39] bg-[#1c2027] px-3 py-1.5" role="status">
          <p className="min-w-0 flex-1 truncate text-[11px] text-[#c3c9d4]" title={notice}>{notice}</p>
          <button type="button" onClick={() => setNotice(null)} aria-label="Dismiss notice" className="shrink-0 rounded p-0.5 text-[#9aa3b2] hover:text-white"><X size={12} /></button>
        </div>
      )}
      {kind === "pixel_art" && project && (
        <div className="shrink-0 border-b border-[#ffb224]/60 bg-[#ffb224]/10 px-3 py-1.5" role="note">
          <p className="text-[11px] text-[#eef0f4]">
            <strong>Pixel-art project:</strong> automatic proposals are unreliable here (measured ~1-in-6 correct).
            Manual selection is the supported path. Canvas uses nearest-neighbour; grid appears at ≥200% zoom.
          </p>
        </div>
      )}
      {externalChange !== null && (
        <div className="flex shrink-0 items-center gap-2 border-b border-[#6cb2f5]/60 bg-[#6cb2f5]/10 px-3 py-2" role="alert">
          <p className="flex-1 text-xs text-[#eef0f4]">
            The project changed outside this editor (head now #{externalChange}, you had #{knownHeadRef.current}).
            Your open preview/stroke was <strong>never</strong> overwritten. Reload to take the external state.
          </p>
          <Button size="sm" className="h-7 shrink-0 px-2 text-xs" variant="primary" isDisabled={!!busy} onPress={() => void reloadAfterExternal()}>
            {pending ? "Discard preview + reload" : "Reload project"}
          </Button>
          <Button size="sm" className="h-7 shrink-0 px-2 text-xs" variant="secondary" isDisabled={!!busy}
            onPress={() => { setExternalChange(null); knownHeadRef.current = headOp; setNotice("Kept local view; external-change banner dismissed. Next external change will banner again."); }}>
            Keep local view
          </Button>
        </div>
      )}

      {helpOpen && (
        <div className="absolute right-3 top-14 z-20 w-[420px] max-w-[92vw] rounded-xl border border-[#2a2f39] bg-[#16191f] p-4 shadow-2xl" role="dialog" aria-label="Keyboard shortcuts">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-sm font-semibold">Keyboard shortcuts</h2>
            <button type="button" onClick={() => setHelpOpen(false)} aria-label="Close shortcuts"><X size={15} /></button>
          </div>
          <dl className="mt-2 space-y-1.5 text-xs">
            {SHORTCUT_HELP.map(([keys, what]) => (
              <div key={keys} className="flex gap-3">
                <dt className="w-44 shrink-0 font-mono2 text-[#ffb224]">{keys}</dt>
                <dd className="text-[#c3c9d4]">{what}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-3 text-[11px] text-[#9aa3b2]">Shortcuts never fire while typing in a field. Click the canvas to focus it for arrow-key cursor work.</p>
        </div>
      )}

      {/* ------------------------------------------------------------ body */}
      {!project ? (
        <main className="min-h-0 flex-1">
          <Welcome
            bridgeState={bridgeState}
            workspace={health?.workspace ?? null}
            bridgeUrl={(client.transport as DevBridgeTransport).baseUrl}
            busy={!!busy}
            onRetry={() => void connect()}
            onOpenProject={(p) => void openProject(p)}
            onCreateProject={(p, k, f) => void createProject(p, k, f)}
            onCreateFromPath={(p, k, ip) => void createProjectFromPath(p, k, ip)}
          />
        </main>
      ) : (
        <main className="app-main flex min-h-0 flex-1">
          {/* tool rail */}
          <nav aria-label="Tools" className="flex w-16 shrink-0 flex-col items-center gap-1 border-r border-[#2a2f39] bg-[#16191f] px-1.5 py-2">
            {TOOLS.map((t) => {
              const Icon = TOOL_ICONS[t.id];
              const active = tool === t.id && !tempHand;
              return (
                <button key={t.id} type="button" onClick={() => setTool(t.id)} aria-pressed={active}
                  title={`${t.label} (${t.shortcut}) — ${t.hint}`}
                  className={`flex w-full flex-col items-center gap-0.5 rounded-md px-1 py-1.5 text-[9px] leading-tight ${
                    active ? "bg-[#ffb224] text-[#1a1200] font-semibold" : "text-[#c3c9d4] hover:bg-[#1c2027]"
                  }`}>
                  <Icon size={17} aria-hidden />
                  <span>{t.label.split(" ")[0]}</span>
                  <span className={`font-mono2 text-[8px] ${active ? "text-[#1a1200]/70" : "text-[#9aa3b2]"}`}>{t.shortcut}</span>
                </button>
              );
            })}
            <div className="mt-auto w-full border-t border-[#2a2f39] pt-2">
              <label className="block text-center text-[9px] text-[#9aa3b2]" htmlFor="brush-radius">
                radius {brushRadius}
              </label>
              <input id="brush-radius" type="range" min={1} max={120} value={brushRadius} aria-label="Brush radius in pixels"
                onChange={(e) => setBrushRadius(clampBrushRadius(Number(e.target.value)))}
                className="w-full" />
              <label className="mt-1 block text-center text-[9px] text-[#9aa3b2]" htmlFor="new-region-label">
                new label
              </label>
              <input id="new-region-label" value={newRegionLabel} onChange={(e) => setNewRegionLabel(e.target.value)}
                placeholder="arm_left"
                className="h-7 w-full rounded border border-[#2a2f39] bg-[#0e1013] px-1 font-mono2 text-[10px] text-[#eef0f4]"
                title="Label for a region created by drawing when no region is active" />
            </div>
          </nav>

          {/* canvas centre */}
          <section className="relative min-w-0 flex-1" aria-label="Canvas">
            <CanvasGL
              ref={canvasHandleRef}
              imageUrl={imageUrl}
              compareImageUrl={previewImageUrl}
              compareOn={compareOn}
              imageWidth={dims.w}
              imageHeight={dims.h}
              kind={kind}
              tool={tool}
              tempHand={tempHand}
              brushRadius={brushRadius}
              overlays={overlays}
              bboxOutlines={bboxOutlines}
              onGestureCommit={(c) => void commitGesture(c)}
              onPick={(pt) => handlePick(pt)}
              onCursor={setCursorPt}
              onZoom={setZoomLevel}
              onGestureActive={(a) => { gestureActiveRef.current = a; }}
              onOverlayFail={onOverlayFail}
            />
            <div className="absolute bottom-3 right-3 flex items-center gap-1.5">
              <span className="rounded border border-[#2a2f39] bg-[#16191f]/95 px-2 py-1 font-mono2 text-[11px] text-[#c3c9d4]">
                {Math.round(zoomLevel * 100)}%
              </span>
              <Button size="sm" className="h-7 px-2 text-xs" variant="secondary" onPress={() => canvasHandleRef.current?.fit()}
                aria-label="Fit image to canvas">
                <Maximize size={12} aria-hidden /> Fit
              </Button>
            </div>
            <p className="absolute bottom-3 left-3 max-w-[46%] truncate rounded border border-[#2a2f39] bg-[#16191f]/95 px-2 py-1 text-[10px] text-[#9aa3b2]" title={toolDef(tool).hint}>
              {toolDef(tool).label}: {toolDef(tool).hint}
            </p>
          </section>

          {/* right panels */}
          <aside className="side-panel flex w-[330px] shrink-0 flex-col border-l border-[#2a2f39] bg-[#16191f]" aria-label="Panels">
            <Tabs selectedKey={tab} onSelectionChange={(k) => setTab(String(k))} className="flex min-h-0 flex-1 flex-col">
              <Tabs.ListContainer className="shrink-0 border-b border-[#2a2f39] px-2 pt-2">
                <Tabs.List aria-label="Right panels">
                  <Tabs.Tab id="regions"><span className="px-2 text-xs">Regions</span><Tabs.Indicator /></Tabs.Tab>
                  <Tabs.Tab id="properties"><span className="px-2 text-xs">Properties</span><Tabs.Indicator /></Tabs.Tab>
                  <Tabs.Tab id="providers"><span className="px-2 text-xs">Providers</span><Tabs.Indicator /></Tabs.Tab>
                </Tabs.List>
              </Tabs.ListContainer>
              <div className="min-h-0 flex-1 overflow-y-auto">
                <Tabs.Panel id="regions">
                  <RegionsTab
                    regions={regions}
                    proposals={proposals}
                    activeRegionId={activeRegionId}
                    selectedProposalId={selectedProposalId}
                    onSelectRegion={(id) => { setActiveRegionId(id); }}
                    onSelectProposal={(id) => { setSelectedProposalId(id); }}
                    onToggleVisible={(r, v) => void regionAction("Updating visibility…", () => client.setRegionVisible(project, r.id, v))}
                    onRename={(r, label) => void regionAction("Renaming region…", () => client.renameRegion(project, r.id, label),
                      (res) => { setNotice(`Renamed to “${label}” (new region id; previous record superseded).`); return res.id; })}
                    onDelete={(r) => {
                      if (window.confirm(`Delete region “${r.label ?? r.id}”? This appends a delete op to history.`)) {
                        void regionAction("Deleting region…", () => client.deleteRegion(project, r.id),
                          () => { if (activeRegionId === r.id) setActiveRegionId(null); return undefined; });
                      }
                    }}
                    onDuplicate={(r) => void regionAction("Duplicating region…", () => client.duplicateRegion(project, r.id), (res) => res.id)}
                    onRevalidate={(r) => void regionAction("Revalidating region…", () => client.revalidateRegion(project, r.id))}
                    onAcceptProposal={(p) => void attempt("Accepting proposal…", async () => {
                      const res = await client.acceptProposal(project, p.id);
                      await refreshProject(project, { image: false });
                      if (p.id === fixProposalId) setFixProposalId(null);
                      if (res?.id) setActiveRegionId(res.id);
                      setNotice(`Accepted proposal as “${res?.label ?? p.display_label ?? p.prompt}”.`);
                    })}
                    onFixProposal={(p) => {
                      setFixProposalId(p.id);
                      setSelectedProposalId(p.id);
                      setNotice(`Fix mode: draw the corrected mask for “${p.display_label ?? p.prompt}” — it accepts, applies, then deletes the uncorrected copy.`);
                    }}
                    fixProposalId={fixProposalId}
                    onCancelFix={() => setFixProposalId(null)}
                    onRejectProposal={() => setNotice("Reject is unavailable: the bridge contract has no proposal-reject op (M2).")}
                    pairs={pairs}
                    pairMaskInfo={pairMaskInfo}
                    onCheckPairMasks={(pair) => void onCheckPairMasks(pair)}
                    onSwapPair={(l, r) => void onSwapPair(l, r)}
                    segmentAvailable={segmentAvailable}
                    segmentReason={segmentCap ? `${segmentCap.status}: ${segmentCap.reason ?? ""}` : "grounding-sam not reported"}
                    analyseLabels={analyseLabels}
                    onAnalyseLabels={setAnalyseLabels}
                    onRunAnalyse={() => void onRunAnalyse()}
                    onImportMask={(label, file) => void onImportMask(label, file)}
                    onImportMaskPath={(path) => void onImportMaskPath(path)}
                    failedOverlayIds={new Set(failedOverlays.map((x) => x.replace("region:", "")))}
                    busy={!!busy}
                  />
                </Tabs.Panel>
                <Tabs.Panel id="properties">
                  <PropertiesTab
                    activeRegion={activeRegion}
                    selectedProposal={selectedProposal as unknown as Region | null}
                    capabilities={capabilities}
                    lastPreviewMaskPixels={pending && activeRegion && pending.region_id === activeRegion.id ? (pending.affected.mask_pixels ?? null) : null}
                    hasPending={!!pending}
                    busy={!!busy}
                    onRunRecolour={onRunRecolour}
                    onRunWarp={onRunWarp}
                    onRunFill={onRunFill}
                    exportPath={exportPath}
                    onExportPath={setExportPath}
                    onExport={() => void doExport()}
                  />
                </Tabs.Panel>
                <Tabs.Panel id="providers">
                  <ProvidersTab capabilities={capabilities} busy={!!busy}
                    onRefresh={() => void attempt("Refreshing capabilities…", async () => {
                      setCapabilities(await client.capabilities());
                    })} />
                </Tabs.Panel>
              </div>
            </Tabs>
          </aside>
        </main>
      )}

      {/* --------------------------------------------- bottom: history + pending */}
      {project && (
        <div className="shrink-0 border-t border-[#2a2f39] bg-[#16191f]">
          <div className="flex items-center gap-2 px-3 py-1">
            <button type="button" onClick={() => setHistoryOpen((v) => !v)} aria-expanded={historyOpen}
              className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-[#c3c9d4] hover:text-white">
              {historyOpen ? <ChevronDown size={13} aria-hidden /> : <History size={13} aria-hidden />}
              History
            </button>
            <span className="font-mono2 text-[11px] text-[#9aa3b2]">
              head #{headOp} · {historyOps.length} op(s){busy ? ` · ${busy}` : ""}
            </span>
            <span className="flex-1" />
            <span className="text-[10px] text-[#9aa3b2]">Click an entry to undo/redo-step to it</span>
          </div>
          {historyOpen && <HistoryDrawer ops={historyOps} headOp={headOp} busy={!!busy} onStepTo={(i) => void stepHistoryTo(i)} />}
          {pending && (
            <PendingStrip
              preview={pending}
              beforeUrl={imageUrl}
              afterUrl={previewImageUrl}
              confirmDegraded={confirmDegraded}
              onConfirmChange={setConfirmDegraded}
              onKeep={() => void doKeep()}
              onDiscard={() => void doDiscard()}
              busy={!!busy}
            />
          )}
        </div>
      )}

      {/* ------------------------------------------------------ status bar */}
      <footer className="flex h-7 shrink-0 items-center gap-4 overflow-hidden border-t border-[#2a2f39] bg-[#0e1013] px-3 font-mono2 text-[11px] text-[#9aa3b2]">
        <span>zoom {Math.round(zoomLevel * 100)}%</span>
        <span>{dims.w > 0 ? `${dims.w}×${dims.h}` : "— × —"}</span>
        <span>cursor {cursorPt ? `${cursorPt[0]}, ${cursorPt[1]}` : "—, —"}</span>
        <span className="min-w-0 flex-1 truncate" title={outsideStatus}>{outsideStatus}</span>
        <span className={bridgeState === "online" ? "text-[#4cc38a]" : "text-[#ff6369]"}>
          {bridgeState === "online" ? "● online" : "○ offline"}
        </span>
        {busy && <span className="text-[#ffb224]">{busy}</span>}
      </footer>
    </div>
  );
}
