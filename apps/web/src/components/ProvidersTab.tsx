import { Button } from "@heroui/react";
import { RefreshCw } from "lucide-react";
import type { ProviderCapability } from "../api/engine";

export const KNOWN_ENV_VARS: Record<string, string[]> = {
  "lama-onnx": ["SEMENT_LAMA_MODEL"],
  "sd-inpaint": ["SEMENT_SD_INPAINT_MODEL"],
  "grounding-sam": ["SEMENT_GDINO_MODEL", "SEMENT_SAM2_MODEL"],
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

interface Props {
  capabilities: ProviderCapability[];
  onRefresh: () => void;
  busy: boolean;
}

export default function ProvidersTab({ capabilities, onRefresh, busy }: Props) {
  const kinds = [...new Set(capabilities.map((c) => c.kind))];
  return (
    <div className="flex flex-col gap-4 p-3">
      <div className="flex items-center justify-between">
        <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#9aa3b2]">
          Providers ({capabilities.filter((c) => c.status === "available").length}/{capabilities.length} available)
        </h3>
        <Button size="sm" className="h-7 px-2 text-xs" variant="secondary" isDisabled={busy} onPress={onRefresh}>
          <RefreshCw size={12} aria-hidden /> Refresh
        </Button>
      </div>
      <p className="text-[11px] leading-relaxed text-[#9aa3b2]">
        A provider is shown available only when its weights verify. Model download/install lives in the
        M2 install flow (architecture R7) — nothing downloads from this panel. To use a local snapshot,
        set the env var listed on the row.
      </p>
      {capabilities.length === 0 && <p className="text-xs text-[#9aa3b2]">No capabilities reported by the bridge yet.</p>}
      {kinds.map((kind) => (
        <section key={kind} aria-label={KIND_LABEL[kind] ?? kind}>
          <h4 className="text-[11px] font-semibold uppercase tracking-wide text-[#c3c9d4]">{KIND_LABEL[kind] ?? kind}</h4>
          <ul className="mt-1.5 space-y-1.5">
            {capabilities.filter((c) => c.kind === kind).map((c) => {
              const env = envVarsFor(c);
              const licence = c.licence_spdx ?? c.license_spdx ?? "—";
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
                  </dl>
                  {c.reason && <p className="mt-1 text-[11px] leading-snug text-[#ffb224]">{c.reason}</p>}
                </li>
              );
            })}
          </ul>
        </section>
      ))}
    </div>
  );
}
