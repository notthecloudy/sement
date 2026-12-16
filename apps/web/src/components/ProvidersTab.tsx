import { Button, Checkbox, Modal, useOverlayState } from "@heroui/react";
import { RefreshCw } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  createEngineClient,
  EngineError,
  type InstallStatus,
  type ProviderCapability,
} from "../api/engine";

export const KNOWN_ENV_VARS: Record<string, string[]> = {
  "lama-onnx": ["SEMENT_LAMA_MODEL", "SEMENT_MODELS_DIR"],
  "sd-inpaint": ["SEMENT_SD_INPAINT_MODEL", "SEMENT_MODELS_DIR"],
  "grounding-sam": ["SEMENT_GDINO_MODEL", "SEMENT_SAM2_MODEL", "SEMENT_MODELS_DIR"],
};

export function envVarsFor(c: ProviderCapability): string[] {
  if (c.env_vars && c.env_vars.length) return c.env_vars;
  if (c.env_var) return [c.env_var];
  return KNOWN_ENV_VARS[c.id] ?? [];
}

const KIND_LABEL: Record<string, string> = {
  segment: "Segmentation (analyse)",
  inpaint: "Fill / inpaint",
  color: "Recolour (core)",
  warp: "Warp (core)",
};

export function statusText(status: string): string {
  switch (status) {
    case "available": return "Available";
    case "missing_weights": return "Missing weights";
    case "missing": return "Missing";
    case "unavailable": return "Unavailable";
    default: return status;
  }
}

/** Mirrors sement.installer.PROVIDER_MODELS (pinned revisions, full SHAs). */
export interface InstallableInfo {
  repos: { repo: string; revision: string }[];
  licence: string;
  destLabel: string;
  requiresOpenrail: boolean;
}

export const INSTALLABLE_PROVIDERS: Record<string, InstallableInfo> = {
  "lama-onnx": {
    repos: [
      { repo: "opencv/inpainting_lama", revision: "aee6d22f0a13e5e35af1c9a1c3afd62841fc6f3f" },
    ],
    licence: "Apache-2.0",
    destLabel: "models/lama/lama.onnx",
    requiresOpenrail: false,
  },
  "grounding-sam": {
    repos: [
      { repo: "IDEA-Research/grounding-dino-tiny", revision: "a2bb814dd30d776dcf7e30523b00659f4f141c71" },
      { repo: "facebook/sam2.1-hiera-small", revision: "ee5bba1d82bb8749febdf90f45e84b687142ba03" },
    ],
    licence: "Apache-2.0",
    destLabel: "models/grounding-dino-tiny/ + models/sam2.1-hiera-small/",
    requiresOpenrail: false,
  },
  "sd-inpaint": {
    repos: [
      {
        repo: "stable-diffusion-v1-5/stable-diffusion-inpainting",
        revision: "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb",
      },
    ],
    licence: "CreativeML-OpenRAIL-M",
    destLabel: "models/sd-inpainting/",
    requiresOpenrail: true,
  },
};

const BUSY_TEXT = "Downloading… (this can take minutes; the app stays responsive)";

interface Props {
  capabilities: ProviderCapability[];
  onRefresh: () => void;
  busy: boolean;
}

export default function ProvidersTab({ capabilities, onRefresh, busy }: Props) {
  const client = useMemo(() => createEngineClient(), []);
  const [statuses, setStatuses] = useState<Record<string, InstallStatus>>({});
  const [confirmFor, setConfirmFor] = useState<string | null>(null);
  const [openrailAccepted, setOpenrailAccepted] = useState(false);
  const [installingId, setInstallingId] = useState<string | null>(null);
  const [installError, setInstallError] = useState<{
    providerId: string;
    code: string;
    message: string;
  } | null>(null);
  const modalState = useOverlayState({
    isOpen: confirmFor !== null,
    onOpenChange: (open) => {
      if (!open) setConfirmFor(null);
    },
  });

  const installableIds = useMemo(
    () =>
      capabilities
        .map((c) => c.id)
        .filter((id) => INSTALLABLE_PROVIDERS[id])
        .join(","),
    [capabilities],
  );

  const fetchStatuses = useCallback(async () => {
    const ids = installableIds ? installableIds.split(",") : [];
    const entries = await Promise.all(
      ids.map(async (id) => {
        try {
          return [id, await client.installStatus(id)] as const;
        } catch {
          return null;
        }
      }),
    );
    setStatuses(Object.fromEntries(entries.filter(Boolean) as [string, InstallStatus][]));
  }, [client, installableIds]);

  useEffect(() => {
    void fetchStatuses();
  }, [fetchStatuses]);

  const openConfirm = (id: string) => {
    setInstallError(null);
    setOpenrailAccepted(false);
    setConfirmFor(id);
  };

  const doInstall = async () => {
    if (!confirmFor || installingId) return;
    const id = confirmFor;
    const info = INSTALLABLE_PROVIDERS[id];
    setInstallingId(id);
    setInstallError(null);
    try {
      await client.installProvider(id, info?.requiresOpenrail ? openrailAccepted : false);
      await fetchStatuses();
      onRefresh();
      setConfirmFor(null);
    } catch (err) {
      const e = err instanceof EngineError ? err : new EngineError("E_INSTALL", String(err));
      setInstallError({ providerId: id, code: e.code, message: e.message });
    } finally {
      setInstallingId(null);
    }
  };

  const kinds = [...new Set(capabilities.map((c) => c.kind))];
  const confirmInfo = confirmFor ? INSTALLABLE_PROVIDERS[confirmFor] : undefined;
  const confirmStatus = confirmFor ? statuses[confirmFor] : undefined;
  const modalError = confirmFor && installError?.providerId === confirmFor ? installError : null;

  return (
    <div className="flex flex-col gap-4 p-3">
      <div className="flex items-center justify-between">
        <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#9aa3b2]">
          Providers ({capabilities.filter((c) => c.status === "available").length}/{capabilities.length} available)
        </h3>
        <Button size="sm" className="h-7 px-2 text-xs" variant="secondary" isDisabled={busy || !!installingId} onPress={onRefresh}>
          <RefreshCw size={12} aria-hidden /> Refresh
        </Button>
      </div>
      <p className="text-[11px] leading-relaxed text-[#9aa3b2]">
        A provider is shown available only when its weights verify. Download installs pinned,
        hash-verified weights under the workspace <span className="font-mono2">models/</span> directory
        (the same layout <span className="font-mono2">SEMENT_MODELS_DIR</span> points at) — downloads are
        explicit only; providers never download at inference. Or set the env var listed on the row.
      </p>
      {capabilities.length === 0 && <p className="text-xs text-[#9aa3b2]">No capabilities reported by the bridge yet.</p>}
      {kinds.map((kind) => (
        <section key={kind} aria-label={KIND_LABEL[kind] ?? kind}>
          <h4 className="text-[11px] font-semibold uppercase tracking-wide text-[#c3c9d4]">{KIND_LABEL[kind] ?? kind}</h4>
          <ul className="mt-1.5 space-y-1.5">
            {capabilities.filter((c) => c.kind === kind).map((c) => {
              const env = envVarsFor(c);
              const licence = c.licence_spdx ?? c.license_spdx ?? "—";
              const installable = INSTALLABLE_PROVIDERS[c.id];
              const status = statuses[c.id];
              const rowError = installError?.providerId === c.id ? installError : null;
              const firstSha = status?.record?.files?.[0]?.sha256;
              return (
                <li key={c.id} className="rounded-md border border-[#2a2f39] bg-[#1c2027] p-2">
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="font-mono2 text-xs font-semibold text-[#eef0f4]">{c.id}</span>
                    <span className={`font-mono2 text-[10px] font-semibold uppercase ${c.status === "available" ? "text-[#4cc38a]" : "text-[#ffb224]"}`}>
                      {c.status === "available" ? "● " : "○ "}{statusText(c.status)}
                    </span>
                  </div>
                  <dl className="mt-1 space-y-0.5 text-[11px] text-[#9aa3b2]">
                    <div className="flex justify-between gap-2"><dt>Licence</dt><dd className="font-mono2 text-[#c3c9d4]">{licence}</dd></div>
                    <div className="flex justify-between gap-2"><dt>Version</dt><dd className="font-mono2 text-[#c3c9d4]">{c.version ?? "—"}</dd></div>
                    <div className="flex justify-between gap-2"><dt>VRAM estimate</dt><dd className="font-mono2 text-[#c3c9d4]">{c.vram_estimate_mb ?? 0} MB</dd></div>
                    {env.length > 0 && (
                      <div className="flex justify-between gap-2"><dt>Env var</dt><dd className="font-mono2 text-[#c3c9d4]">{env.join(", ")}</dd></div>
                    )}
                    {installable && status?.installed && (
                      <>
                        <div className="flex justify-between gap-2">
                          <dt>Installed path</dt>
                          <dd className="font-mono2 break-all text-right text-[#c3c9d4]">{status.path}</dd>
                        </div>
                        {firstSha && (
                          <div className="flex justify-between gap-2">
                            <dt>Record sha256</dt>
                            <dd className="font-mono2 text-[#c3c9d4]">{firstSha.slice(0, 12)}…</dd>
                          </div>
                        )}
                      </>
                    )}
                  </dl>
                  {c.reason && <p className="mt-1 text-[11px] leading-snug text-[#ffb224]">{c.reason}</p>}
                  {installable && (
                    <div className="mt-1.5 flex flex-col items-start gap-1">
                      <Button
                        size="sm"
                        className="h-7 px-2 text-xs"
                        variant="secondary"
                        isDisabled={!!installingId}
                        onPress={() => openConfirm(c.id)}
                      >
                        Download
                      </Button>
                      {installingId === c.id && (
                        <p className="text-[11px] leading-snug text-[#c3c9d4]">{BUSY_TEXT}</p>
                      )}
                      {rowError && !confirmFor && (
                        <p className="text-[11px] leading-snug text-[#ffb224]">
                          {rowError.code}: {rowError.message}
                        </p>
                      )}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      ))}

      <Modal state={modalState}>
        <Modal.Backdrop isDismissable={!installingId}>
          <Modal.Container>
            <Modal.Dialog>
              <Modal.Header>
                <Modal.Heading>Download {confirmFor} weights</Modal.Heading>
              </Modal.Header>
              <Modal.Body>
                {confirmInfo && (
                  <div className="flex flex-col gap-2 text-[11px] leading-relaxed text-[#9aa3b2]">
                    <dl className="space-y-0.5">
                      {confirmInfo.repos.map((r) => (
                        <div key={r.repo} className="flex justify-between gap-2">
                          <dt>Repository</dt>
                          <dd className="font-mono2 break-all text-right text-[#c3c9d4]">
                            {r.repo} @ {r.revision}
                          </dd>
                        </div>
                      ))}
                      <div className="flex justify-between gap-2">
                        <dt>Licence</dt>
                        <dd className="font-mono2 text-[#c3c9d4]">{confirmInfo.licence}</dd>
                      </div>
                      <div className="flex justify-between gap-2">
                        <dt>Destination</dt>
                        <dd className="font-mono2 break-all text-right text-[#c3c9d4]">
                          {confirmStatus?.path || confirmInfo.destLabel}
                        </dd>
                      </div>
                    </dl>
                    <p>
                      Pinned to the revision above and SHA-256 verified after download. This can
                      take several minutes for large models.
                    </p>
                    {confirmInfo.requiresOpenrail && (
                      <Checkbox isSelected={openrailAccepted} onChange={setOpenrailAccepted}>
                        <Checkbox.Content>
                          <Checkbox.Control>
                            <Checkbox.Indicator />
                          </Checkbox.Control>
                          I accept the CreativeML OpenRAIL-M licence terms for this model.
                        </Checkbox.Content>
                      </Checkbox>
                    )}
                    {installingId && <p className="text-[#c3c9d4]">{BUSY_TEXT}</p>}
                    {modalError && (
                      <p className="text-[#ffb224]">
                        {modalError.code}: {modalError.message}
                      </p>
                    )}
                  </div>
                )}
              </Modal.Body>
              <Modal.Footer>
                <Button
                  size="sm"
                  variant="secondary"
                  isDisabled={!!installingId}
                  onPress={() => setConfirmFor(null)}
                >
                  Cancel
                </Button>
                <Button
                  size="sm"
                  isDisabled={
                    !!installingId ||
                    !confirmInfo ||
                    (confirmInfo.requiresOpenrail && !openrailAccepted)
                  }
                  onPress={() => void doInstall()}
                >
                  Install
                </Button>
              </Modal.Footer>
            </Modal.Dialog>
          </Modal.Container>
        </Modal.Backdrop>
      </Modal>
    </div>
  );
}
