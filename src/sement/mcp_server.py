"""Thin MCP adapter over :class:`sement.engine.Engine`.

SDK pin: ``mcp==2.3.0`` (see pyproject.toml / uv.lock).  The installed
2.x SDK exposes ``MCPServer`` at ``mcp.server.mcpserver`` (the v1
``FastMCP`` name is gone); tools are registered with
``@server.tool(structured_output=True)`` on type-hinted functions
returning ``dict[str, Any]`` and the server is run with
``server.run(transport="stdio")``.  :func:`create_server` falls back to
``mcp.server.fastmcp.FastMCP`` if a v1 SDK is ever installed, so swapping
SDKs touches only this file: all tool logic lives in the plain
``(workspace, ...)`` functions below, which return plain dicts/lists and
convert every failure to ``{"error_code": ..., "message": ...}`` instead
of raising (no stack traces reach the client).

Workspace confinement: every path argument (project, image, masks,
export output, mask entries) is resolved against ``--workspace`` and
rejected with ``E_INVALID_PATH`` when it is absolute outside the
workspace or escapes via ``..``/symlinks.  There is deliberately no
shell, generic file-read, or arbitrary-path tool.

Launch: ``python -m sement.mcp_server --workspace <DIR>`` (stdio).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .engine import Engine, decode_image, encode_png
from .registry import canonical_provider_id, capabilities_dict, get_provider_info
from .schema import ProviderMissingError, SementError

__all__ = [
    "accept_proposal",
    "analyse",
    "apply_mask_op",
    "capabilities",
    "commit_preview",
    "create_region",
    "create_server",
    "current_info",
    "delete_region",
    "discard_preview",
    "duplicate_region",
    "export_image",
    "history",
    "import_image",
    "import_manual_masks",
    "inspect_project",
    "list_regions",
    "main",
    "preview_fill",
    "preview_recolour",
    "preview_warp",
    "redo",
    "register_tools",
    "rename_region",
    "revalidate_region",
    "set_region_visible",
    "undo",
    "WorkspaceTools",
]

# ---------------------------------------------------------------------------
# errors / workspace confinement


class _ToolError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


def _error_dict(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, _ToolError):
        return {"error_code": exc.code, "message": exc.message}
    if isinstance(exc, SementError):
        msg = str(exc)
        prefix = f"{exc.code}: "
        if msg.startswith(prefix):
            msg = msg[len(prefix):]
        return {"error_code": exc.code, "message": msg}
    if isinstance(exc, FileNotFoundError):
        return {"error_code": "E_NO_TARGET", "message": str(exc) or "not found"}
    if isinstance(exc, json.JSONDecodeError):
        return {"error_code": "E_INVALID_REGION", "message": f"invalid JSON: {exc}"}
    if isinstance(exc, (KeyError, TypeError, ValueError)):
        return {"error_code": "E_INVALID_REGION", "message": str(exc)}
    return {"error_code": "E_ERROR", "message": str(exc) or exc.__class__.__name__}


def _ws(workspace: str | Path | None) -> Path:
    if workspace is None or not str(workspace).strip():
        raise _ToolError("E_INVALID_PATH", "workspace required")
    return Path(workspace).expanduser().resolve()


def _inside(ws: Path, user: Any, what: str = "path", base: Path | None = None) -> Path:
    """Resolve ``user`` against ``base`` (default workspace); reject escapes.

    Both sides are fully resolved (symlinks followed) before the containment
    check, so a symlink inside the workspace pointing outside is rejected.
    """
    if user is None or (isinstance(user, str) and not user.strip()):
        raise _ToolError("E_INVALID_PATH", f"{what} required")
    ws_resolved = Path(ws).resolve()
    p = Path(str(user)).expanduser()
    cand = p if p.is_absolute() else (base or ws) / p
    cand = cand.resolve()
    if cand != ws_resolved and ws_resolved not in cand.parents:
        raise _ToolError("E_INVALID_PATH", f"{what} escapes workspace: {user!r}")
    return cand


# ---------------------------------------------------------------------------
# helpers


def _source_dict(manifest) -> dict[str, Any]:
    src = manifest.source.model_dump(mode="json")
    src["sha256"] = manifest.source.blob
    return src


def _region_dict(region) -> dict[str, Any]:
    label = getattr(region, "label", None)
    return {
        "id": region.id,
        "label": label,
        # Display fallback: drafts carry their suggested label in prompt.
        "display_label": label or getattr(region, "prompt", None) or label,
        "custom": bool(getattr(region, "custom", False)),
        "stale": bool(getattr(region, "stale", False)),
        "status": getattr(region, "status", "accepted"),
        "scope": getattr(region, "scope", "character"),
        "character_id": region.character_id,
        "bbox": list(region.bbox),
        "confidence": region.confidence.model_dump(mode="json"),
        "mask_blob": region.mask_blob,
        "depth_rank": getattr(region, "depth_rank", 0),
        "visible": getattr(region, "visible", True),
        "derived_from": list(getattr(region, "derived_from", []) or []),
        "provenance": region.provenance.model_dump(mode="json"),
    }


def _proposal_dict(proposal) -> dict[str, Any]:
    return {
        "id": proposal.id,
        "prompt": getattr(proposal, "prompt", None),
        "label": getattr(proposal, "label", None),
        "display_label": getattr(proposal, "label", None)
        or getattr(proposal, "prompt", None),
        "status": getattr(proposal, "status", "proposal"),
        "scope": getattr(proposal, "scope", "character"),
        "character_id": proposal.character_id,
        "bbox": list(proposal.bbox),
        "confidence": proposal.confidence.model_dump(mode="json"),
        "mask_blob": proposal.mask_blob,
        "source_head_op": proposal.source_head_op,
        "source_sha256": proposal.source_sha256,
        "provenance": proposal.provenance.model_dump(mode="json"),
    }


MASK_OPS = {
    "brush", "polygon", "lasso", "rectangle", "ellipse", "grow",
    "contract", "feather", "invert", "union", "intersect", "subtract",
    "duplicate", "clear",
}


def _affected_breakdown(engine, result) -> dict[str, Any]:
    """R4: requested-vs-actual affected info from an existing engine Result.

    Only fields already carried by Result/metrics are surfaced (no invented
    numbers); counts absent from metrics (e.g. vacated_count) stay absent.
    """
    metrics = dict(getattr(result, "metrics", None) or {})
    params = dict(getattr(result, "params", None) or {})
    region = None
    try:
        region = engine.get_region(result.region_id)
    except Exception:
        region = None
    affected = {
        "requested_region_id": result.region_id,
        "mask_blob": region.mask_blob if region is not None else None,
        "bbox": list(region.bbox) if region is not None else None,
        "affected_blob": getattr(result, "affected_blob", None),
        "mask_pixels": metrics.get("mask_pixels"),
        "affected_pixels": metrics.get("affected_pixels"),
        "grown_px": params.get("feather_px"),
        "outside_diff": metrics.get("outside_diff"),
    }
    if "holes" in metrics:
        affected["holes_count"] = metrics["holes"]
    if "vacated_count" in metrics:
        affected["vacated_count"] = metrics["vacated_count"]
    if getattr(result, "uncertainty_blob", None):
        affected["uncertainty_blob"] = result.uncertainty_blob
    return affected


def _load_engine(ws: Path, project: Any) -> tuple[Engine, Path]:
    proj = _inside(ws, project, "project")
    if not (proj / "manifest.json").is_file():
        raise _ToolError("E_NO_TARGET", f"project not found: {project!r}")
    return Engine(proj), proj


def _selector(selector: Any = None, **kw: Any) -> dict[str, Any]:
    sel: dict[str, Any] = {}
    if selector is not None:
        if not isinstance(selector, dict):
            raise _ToolError("E_NO_TARGET", "selector must be an object")
        sel.update(selector)
    # plain-function callers may pass selector fields as keywords
    for key in ("region_id", "label", "character_id"):
        if kw.get(key) is not None and key not in sel:
            sel[key] = kw[key]
    if sel.get("region_id") is None:
        sel["region_id"] = sel.get("region") or sel.get("id")
    if sel.get("character_id") is None:
        sel["character_id"] = sel.get("character")
    return {
        "region_id": sel.get("region_id"),
        "label": sel.get("label"),
        "character_id": sel.get("character_id"),
    }


def _point(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or "x" not in value or "y" not in value:
        raise _ToolError("E_INVALID_SCALE", f"{name} requires numeric x and y")
    try:
        x, y = float(value["x"]), float(value["y"])
    except (TypeError, ValueError) as exc:
        raise _ToolError("E_INVALID_SCALE", f"{name} requires numeric x and y") from exc
    return {"x": int(x) if x.is_integer() else x, "y": int(y) if y.is_integer() else y}


def _float_or_none(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise _ToolError("E_INVALID_REGION", f"{name} must be a number") from exc


def _int_or_none(value: Any, name: str) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise _ToolError("E_INVALID_REGION", f"{name} must be an integer") from exc


# ---------------------------------------------------------------------------
# plain tool implementations: (workspace, ...) -> dict/list, errors as dicts


def capabilities(workspace: str | Path | None = None) -> Any:
    """Registry snapshot as a list of dicts (engine-native shape)."""
    try:
        _ws(workspace) if workspace is not None else None
        return capabilities_dict()
    except Exception as exc:  # never leak a trace to the client
        return _error_dict(exc)


def inspect_project(workspace: str | Path, project: str) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, proj = _load_engine(ws, project)
        m = engine.manifest
        return {
            "project": str(project),
            "project_dir": str(proj),
            "project_id": m.project_id,
            "schema_version": m.schema_version,
            "source": _source_dict(m),
            "characters": [
                {"id": c.id, "label": c.label, "bbox": list(c.bbox)}
                for c in m.characters
            ],
            "regions": [_region_dict(r) for r in m.regions],
            "proposals": [_proposal_dict(p) for p in getattr(m, "proposals", [])],
            "proposals_count": len(getattr(m, "proposals", [])),
            "head_op": m.head_op,
            "ops_count": len(m.ops),
        }
    except Exception as exc:
        return _error_dict(exc)


def history(workspace: str | Path, project: str) -> Any:
    """Op records as a list of dicts (engine-native shape)."""
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return engine.history()
    except Exception as exc:
        return _error_dict(exc)


def import_image(
    workspace: str | Path, project: str, image: str, kind: str | None = None
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        proj = _inside(ws, project, "project")
        img = _inside(ws, image, "image")
        if not img.is_file():
            raise _ToolError("E_NO_TARGET", f"image not found inside workspace: {image!r}")
        if proj.exists() and ((proj / "manifest.json").exists() or any(proj.iterdir())):
            raise _ToolError("E_PROJECT_EXISTS", f"project already exists: {project!r}")
        engine = Engine.create(proj, img, kind=str(kind) if kind else "photo")
        m = engine.manifest
        return {
            "project": str(project),
            "project_dir": str(proj),
            "project_id": m.project_id,
            "source": _source_dict(m),
            "kind": m.source.kind,
            "head_op": m.head_op,
            "ops_count": len(m.ops),
        }
    except Exception as exc:
        return _error_dict(exc)


def _mask_entries(data: Any) -> list[Any]:
    if isinstance(data, dict):
        entries = data.get("masks") or data.get("regions") or data.get("entries") or []
    else:
        entries = data
    if not isinstance(entries, list):
        raise _ToolError("E_INVALID_REGION", "masks_json must be a list or an object with masks")
    return entries


def _validated_masks(ws: Path, masks_json: Any) -> list[dict[str, Any]]:
    """Resolve/validate every mask path inside the workspace; rewrite to absolute."""
    if isinstance(masks_json, (str, Path)):
        mp = _inside(ws, masks_json, "masks_json")
        if not mp.is_file():
            raise _ToolError("E_NO_TARGET", f"masks_json not found inside workspace: {masks_json!r}")
        try:
            data = json.loads(mp.read_text())
        except json.JSONDecodeError as exc:
            raise _ToolError("E_INVALID_REGION", f"invalid JSON in masks_json: {exc}") from exc
        entries, base = _mask_entries(data), mp.parent
    elif isinstance(masks_json, (dict, list)):
        entries, base = _mask_entries(masks_json), ws
    else:
        raise _ToolError(
            "E_INVALID_REGION", "masks_json must be a workspace path, list, or object"
        )
    out: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict) or "label" not in entry or "mask" not in entry:
            raise _ToolError("E_INVALID_REGION", f"mask entry needs label+mask: {entry!r}")
        mask_path = _inside(ws, entry["mask"], "mask", base=base)
        if not mask_path.is_file():
            raise _ToolError(
                "E_NO_TARGET", f"mask not found inside workspace: {entry['mask']!r}"
            )
        rewritten = dict(entry)
        rewritten["mask"] = str(mask_path)
        out.append(rewritten)
    return out


def import_manual_masks(
    workspace: str | Path, project: str, masks_json: Any
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        entries = _validated_masks(ws, masks_json)  # path checks before loading
        engine, _ = _load_engine(ws, project)
        regions = engine.import_masks(entries)
        return {
            "project": str(project),
            "labels": [r.label for r in regions],
            "count": len(regions),
            "regions": [_region_dict(r) for r in regions],
        }
    except Exception as exc:
        return _error_dict(exc)


def analyse(
    workspace: str | Path,
    project: str,
    labels: Any = None,
    provider: Any = None,
    threshold: Any = None,
    **kw: Any,
) -> dict[str, Any]:
    """Report regions; with labels + an available segment provider, run real ML analysis.

    Without labels, or when the provider is unavailable, keeps the honest
    existing/manual_regions behaviour (ml_analysis_performed False + warnings).
    """
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        m = engine.manifest
        caps = capabilities_dict()
        warnings = [
            f"provider {p['id']} unavailable (status={p['status']}): "
            f"{p['reason'] or 'missing weights'}; ML analysis not performed"
            for p in caps
            if p["status"] != "available"
        ]
        if labels is None:
            labels = kw.get("labels")
        if provider is None:
            provider = kw.get("provider_id") or kw.get("provider")
        if threshold is None:
            threshold = kw.get("threshold")
        if isinstance(labels, str):
            labels = [p.strip() for p in labels.split(",") if p.strip()]
        label_list = [str(x).strip() for x in (labels or []) if str(x).strip()]

        ml_performed = False
        analysis_source = "existing/manual regions only"
        result_regions = m.regions  # accepted regions; analyse never touches them
        result_proposals = list(getattr(m, "proposals", []))
        chosen_provider = None
        analysis_record = None
        if label_list:
            chosen_provider = canonical_provider_id(str(provider or "grounding-sam"))
            info = get_provider_info(chosen_provider)
            if info is not None and info.status == "available":
                try:
                    res = engine.analyse(
                        label_list,
                        provider_id=chosen_provider,
                        threshold=float(threshold) if threshold is not None else 0.25,
                    )
                    ml_performed = True
                    analysis_source = chosen_provider
                    result_proposals = list(res["proposals"])
                    analysis_record = res["analysis"]
                    warnings = list(res["warnings"])
                except ProviderMissingError as exc:
                    warnings.append(
                        f"provider {chosen_provider} unavailable: {exc}; "
                        "ML analysis not performed")
            else:
                reason = info.reason if info else "unknown provider"
                status = info.status if info else "unknown"
                warnings.append(
                    f"provider {chosen_provider} unavailable (status={status}): "
                    f"{reason}; ML analysis not performed")
        elif not m.regions:
            warnings.append("no regions present; no ML analysis performed (manual masks only)")
        return {
            "project": str(project),
            "regions": [_region_dict(r) for r in result_regions],
            "proposals": [_proposal_dict(p) for p in result_proposals],
            "providers": caps,
            "capabilities": caps,
            "provider_statuses": {p["id"]: p["status"] for p in caps},
            "warnings": warnings,
            "ml_analysis_performed": ml_performed,
            "analysis_source": analysis_source,
            "provider": chosen_provider,
            "analysis": analysis_record,
            "head_op": m.head_op,
            "ops_count": len(m.ops),
        }
    except Exception as exc:
        return _error_dict(exc)


def _preview(
    workspace: str | Path,
    project: str,
    selector: Any,
    op: str,
    params: dict[str, Any],
    **kw: Any,
) -> dict[str, Any]:
    ws = _ws(workspace)
    sel = _selector(selector, **kw)
    engine, proj = _load_engine(ws, project)
    request: dict[str, Any] = {"op": op, "params": params, **sel}
    provider = kw.get("provider_id") or kw.get("provider")
    if provider:
        request["provider_id"] = canonical_provider_id(str(provider))
    result = engine.preview(request)
    engine.save_pending(result)
    preview_path = proj / f"preview-{result.result_id}.png"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_bytes(engine.store.get_bytes(result.preview_blob))
    metrics = dict(result.metrics or {})
    metrics["degraded"] = bool(metrics.get("degraded", result.degraded))
    if op == "fill":
        # Classical provider metrics already carry degraded=True; generative
        # (sd-inpaint/lama) metrics carry False. Trust the provider metrics.
        metrics.setdefault("provider", result.actual_provider)
    return {
        "result_id": result.result_id,
        "plan_id": result.plan_id,
        "plan_hash": result.plan_hash,
        "op_type": result.op_type,
        "type": result.op_type,
        "region_id": result.region_id,
        "metrics": metrics,
        "affected": _affected_breakdown(engine, result),
        "degraded": bool(metrics["degraded"]),
        "preview_path": str(preview_path.resolve()),
        "preview_blob": result.preview_blob,
        "provider": result.actual_provider,
        "actual_provider": result.actual_provider,
        "head_op": engine.manifest.head_op,
        "committed": False,
    }


def preview_recolour(
    workspace: str | Path,
    project: str,
    selector: Any = None,
    target_hex: str | None = None,
    strength: float | None = None,
    feather_px: float | None = None,
    **kw: Any,
) -> dict[str, Any]:
    try:
        target = target_hex or kw.get("target") or kw.get("target_hex")
        if not target:
            raise _ToolError("E_INVALID_REGION", "target_hex required")
        params: dict[str, Any] = {"target_hex": str(target)}
        s = _float_or_none(strength if strength is not None else kw.get("strength"), "strength")
        if s is not None:
            params["strength"] = s
        f = _float_or_none(feather_px if feather_px is not None else kw.get("feather_px"), "feather_px")
        if f is not None:
            params["feather_px"] = f
        return _preview(workspace, project, selector, "color", params, **kw)
    except Exception as exc:
        return _error_dict(exc)


def preview_warp(
    workspace: str | Path,
    project: str,
    selector: Any = None,
    anchor: Any = None,
    tip: Any = None,
    target_tip: Any = None,
    feather_px: float | None = None,
    **kw: Any,
) -> dict[str, Any]:
    try:
        params: dict[str, Any] = {
            "anchor": _point(anchor, "anchor"),
            "tip": _point(tip, "tip"),
            "target_tip": _point(target_tip, "target_tip"),
            "hole_fill": "classical",
        }
        f = _float_or_none(feather_px if feather_px is not None else kw.get("feather_px"), "feather_px")
        if f is not None:
            params["feather_px"] = f
        return _preview(workspace, project, selector, "warp", params, **kw)
    except Exception as exc:
        return _error_dict(exc)


def preview_fill(
    workspace: str | Path,
    project: str,
    selector: Any = None,
    feather_px: float | None = None,
    provider: str | None = None,
    prompt: str | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
    steps: int | None = None,
    guidance: float | None = None,
    **kw: Any,
) -> dict[str, Any]:
    try:
        params: dict[str, Any] = {}
        f = _float_or_none(feather_px if feather_px is not None else kw.get("feather_px"), "feather_px")
        if f is not None:
            params["feather_px"] = f
        # Generative params: only provided values are threaded; unset values
        # fall back to provider defaults. provider=None keeps the classical
        # default path unchanged. Aliases resolve in _preview/engine.
        chosen_provider = provider if provider is not None else (
            kw.get("provider_id") or kw.get("provider")
        )
        chosen_prompt = prompt if prompt is not None else kw.get("prompt")
        if chosen_prompt is not None:
            params["prompt"] = str(chosen_prompt)
        chosen_negative = negative_prompt if negative_prompt is not None else kw.get("negative_prompt")
        if chosen_negative is not None:
            params["negative_prompt"] = str(chosen_negative)
        chosen_seed = _int_or_none(seed if seed is not None else kw.get("seed"), "seed")
        if chosen_seed is not None:
            params["seed"] = chosen_seed
        chosen_steps = _int_or_none(steps if steps is not None else kw.get("steps"), "steps")
        if chosen_steps is not None:
            params["steps"] = chosen_steps
        chosen_guidance = _float_or_none(
            guidance if guidance is not None else kw.get("guidance"), "guidance"
        )
        if chosen_guidance is not None:
            params["guidance"] = chosen_guidance
        preview_kw = dict(kw)
        if chosen_provider is not None:
            preview_kw["provider_id"] = chosen_provider
        return _preview(workspace, project, selector, "fill", params, **preview_kw)
    except Exception as exc:
        return _error_dict(exc)


def commit_preview(
    workspace: str | Path, project: str, result_id: str,
    confirm_degraded: bool = False, **kw: Any,
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        result = engine.load_pending(str(result_id))
        op = engine.commit(
            result,
            confirm_degraded=bool(confirm_degraded or kw.get("confirm_degraded", False)),
        )
        return {
            "committed": True,
            "result_id": result.result_id,
            "op_index": op.index,
            "type": op.type,
            "op_type": op.type,
            "output_blob": op.output_blob,
            "head_op": engine.manifest.head_op,
        }
    except Exception as exc:
        return _error_dict(exc)


def discard_preview(
    workspace: str | Path, project: str, result_id: str
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        result = engine.load_pending(str(result_id))
        engine.reject(result)
        return {
            "discarded": True,
            "result_id": result.result_id,
            "head_op": engine.manifest.head_op,
        }
    except Exception as exc:
        return _error_dict(exc)


def undo(workspace: str | Path, project: str) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return {"project": str(project), "head_op": engine.undo()}
    except Exception as exc:
        return _error_dict(exc)


def redo(workspace: str | Path, project: str) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return {"project": str(project), "head_op": engine.redo()}
    except Exception as exc:
        return _error_dict(exc)


def export_image(
    workspace: str | Path, project: str, out_path: str
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        out = _inside(ws, out_path, "out_path")  # escape check before loading
        if out == ws or out.is_dir():
            raise _ToolError("E_INVALID_PATH", "out_path must be a file path inside the workspace")
        engine, _ = _load_engine(ws, project)
        data = encode_png(decode_image(engine.current_image_bytes()))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return {
            "project": str(project),
            "path": str(out),
            "out_path": str(out),
            "sha256": hashlib.sha256(data).hexdigest(),
            "head_op": engine.manifest.head_op,
        }
    except Exception as exc:
        return _error_dict(exc)


def current_info(workspace: str | Path, project: str) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        m = engine.manifest
        current = m.source.blob if m.head_op < 0 else m.ops[m.head_op].output_blob
        return {
            "project": str(project),
            "head_op": m.head_op,
            "source_sha": m.source.blob,
            "source_sha256": m.source.blob,
            "current_sha": current,
            "current_sha256": current,
            "size": [m.source.width, m.source.height],
            "width": m.source.width,
            "height": m.source.height,
            "kind": m.source.kind,
            "ops_count": len(m.ops),
        }
    except Exception as exc:
        return _error_dict(exc)


# --- manual region/mask editing (Lane B) ---


def _check_mask_op(op: Any) -> str:
    name = str(op).strip().lower() if op is not None else ""
    if name not in MASK_OPS:
        raise _ToolError(
            "E_INVALID_REGION",
            f"unknown mask op {op!r}; expected one of {sorted(MASK_OPS)}",
        )
    return name


def _check_params(params: Any) -> dict[str, Any]:
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise _ToolError("E_INVALID_REGION", "params must be an object")
    return dict(params)


def accept_proposal(
    workspace: str | Path, project: str, proposal_id: str,
    actor: str = "user", label: str | None = None, **kw: Any,
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        region = engine.accept_proposal(
            str(proposal_id),
            label=label if label is not None else kw.get("label"),
            actor=str(actor or "user"),
        )
        return _region_dict(region)
    except Exception as exc:
        return _error_dict(exc)


def revalidate_region(
    workspace: str | Path, project: str, region_id: str, actor: str = "user"
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return _region_dict(engine.revalidate_region(
            str(region_id), actor=str(actor or "user")))
    except Exception as exc:
        return _error_dict(exc)


def list_regions(workspace: str | Path, project: str) -> Any:
    """All regions (accepted/superseded/deleted) as summary dicts."""
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return [_region_dict(r) for r in engine.list_regions()]
    except Exception as exc:
        return _error_dict(exc)


def create_region(
    workspace: str | Path, project: str, label: str, op: Any,
    params: Any = None, actor: str = "user",
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        region = engine.create_region(
            str(label),
            {"op": _check_mask_op(op), "params": _check_params(params)},
            actor=str(actor or "user"),
        )
        return _region_dict(region)
    except Exception as exc:
        return _error_dict(exc)


def apply_mask_op(
    workspace: str | Path, project: str, region_id: str, op: Any,
    params: Any = None, actor: str = "user",
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        region = engine.apply_mask_op(
            str(region_id), _check_mask_op(op), _check_params(params),
            actor=str(actor or "user"),
        )
        return _region_dict(region)
    except Exception as exc:
        return _error_dict(exc)


def rename_region(
    workspace: str | Path, project: str, region_id: str, label: str,
    actor: str = "user",
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return _region_dict(engine.rename_region(
            str(region_id), str(label), actor=str(actor or "user")))
    except Exception as exc:
        return _error_dict(exc)


def delete_region(
    workspace: str | Path, project: str, region_id: str, actor: str = "user"
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return _region_dict(engine.delete_region(
            str(region_id), actor=str(actor or "user")))
    except Exception as exc:
        return _error_dict(exc)


def duplicate_region(
    workspace: str | Path, project: str, region_id: str, actor: str = "user"
) -> dict[str, Any]:
    try:
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return _region_dict(engine.duplicate_region(
            str(region_id), actor=str(actor or "user")))
    except Exception as exc:
        return _error_dict(exc)


def set_region_visible(
    workspace: str | Path, project: str, region_id: str, visible: Any,
    actor: str = "user",
) -> dict[str, Any]:
    try:
        if visible is None:
            raise _ToolError("E_INVALID_REGION", "visible required")
        ws = _ws(workspace)
        engine, _ = _load_engine(ws, project)
        return _region_dict(engine.set_region_visible(
            str(region_id), bool(visible), actor=str(actor or "user")))
    except Exception as exc:
        return _error_dict(exc)


class WorkspaceTools:
    """Workspace-bound convenience wrapper over the plain functions."""

    def __init__(self, workspace: str | Path):
        self.workspace = _ws(workspace)

    def capabilities(self) -> Any:
        return capabilities(self.workspace)

    def inspect_project(self, project: str) -> dict[str, Any]:
        return inspect_project(self.workspace, project)

    def history(self, project: str) -> Any:
        return history(self.workspace, project)

    def import_image(self, project: str, image: str, kind: str | None = None) -> dict[str, Any]:
        return import_image(self.workspace, project, image, kind=kind)

    def import_manual_masks(self, project: str, masks_json: Any) -> dict[str, Any]:
        return import_manual_masks(self.workspace, project, masks_json)

    def analyse(self, project: str, labels: Any = None, provider: Any = None,
                **kw: Any) -> dict[str, Any]:
        return analyse(self.workspace, project, labels=labels, provider=provider, **kw)

    def preview_recolour(self, project: str, selector: Any = None, target_hex: str | None = None,
                         strength: float | None = None, feather_px: float | None = None,
                         **kw: Any) -> dict[str, Any]:
        return preview_recolour(self.workspace, project, selector, target_hex,
                                strength=strength, feather_px=feather_px, **kw)

    def preview_warp(self, project: str, selector: Any = None, anchor: Any = None,
                     tip: Any = None, target_tip: Any = None,
                     feather_px: float | None = None, **kw: Any) -> dict[str, Any]:
        return preview_warp(self.workspace, project, selector, anchor, tip, target_tip,
                            feather_px=feather_px, **kw)

    def preview_fill(self, project: str, selector: Any = None,
                     feather_px: float | None = None, provider: str | None = None,
                     prompt: str | None = None, negative_prompt: str | None = None,
                     seed: int | None = None, steps: int | None = None,
                     guidance: float | None = None, **kw: Any) -> dict[str, Any]:
        return preview_fill(self.workspace, project, selector, feather_px=feather_px,
                            provider=provider, prompt=prompt,
                            negative_prompt=negative_prompt, seed=seed, steps=steps,
                            guidance=guidance, **kw)

    def commit_preview(self, project: str, result_id: str,
                       confirm_degraded: bool = False) -> dict[str, Any]:
        return commit_preview(self.workspace, project, result_id,
                              confirm_degraded=confirm_degraded)

    def discard_preview(self, project: str, result_id: str) -> dict[str, Any]:
        return discard_preview(self.workspace, project, result_id)

    def undo(self, project: str) -> dict[str, Any]:
        return undo(self.workspace, project)

    def redo(self, project: str) -> dict[str, Any]:
        return redo(self.workspace, project)

    def export_image(self, project: str, out_path: str) -> dict[str, Any]:
        return export_image(self.workspace, project, out_path)

    def current_info(self, project: str) -> dict[str, Any]:
        return current_info(self.workspace, project)

    def accept_proposal(self, project: str, proposal_id: str,
                        actor: str = "user") -> dict[str, Any]:
        return accept_proposal(self.workspace, project, proposal_id, actor=actor)

    def revalidate_region(self, project: str, region_id: str,
                          actor: str = "user") -> dict[str, Any]:
        return revalidate_region(self.workspace, project, region_id, actor=actor)

    def list_regions(self, project: str) -> Any:
        return list_regions(self.workspace, project)

    def create_region(self, project: str, label: str, op: Any,
                      params: Any = None, actor: str = "user") -> dict[str, Any]:
        return create_region(self.workspace, project, label, op, params, actor=actor)

    def apply_mask_op(self, project: str, region_id: str, op: Any,
                      params: Any = None, actor: str = "user") -> dict[str, Any]:
        return apply_mask_op(self.workspace, project, region_id, op, params,
                             actor=actor)

    def rename_region(self, project: str, region_id: str, label: str,
                      actor: str = "user") -> dict[str, Any]:
        return rename_region(self.workspace, project, region_id, label, actor=actor)

    def delete_region(self, project: str, region_id: str,
                      actor: str = "user") -> dict[str, Any]:
        return delete_region(self.workspace, project, region_id, actor=actor)

    def duplicate_region(self, project: str, region_id: str,
                         actor: str = "user") -> dict[str, Any]:
        return duplicate_region(self.workspace, project, region_id, actor=actor)

    def set_region_visible(self, project: str, region_id: str, visible: Any,
                           actor: str = "user") -> dict[str, Any]:
        return set_region_visible(self.workspace, project, region_id, visible,
                                  actor=actor)


# ---------------------------------------------------------------------------
# MCP registration (the only SDK-touching code besides create_server)


def _register_tool(server: Any, fn: Any, name: str) -> None:
    try:  # mcp 2.x MCPServer.tool(structured_output=...)
        decorator = server.tool(name=name, structured_output=True)
    except TypeError:  # mcp 1.x FastMCP.tool has no structured_output kwarg
        decorator = server.tool(name=name)
    decorator(fn)


def register_tools(server: Any, workspace: str | Path) -> Any:
    """Register all sement tools on ``server`` bound to ``workspace``."""
    ws = _ws(workspace)
    tools = WorkspaceTools(ws)

    def capabilities_tool() -> dict[str, Any]:
        """List provider capabilities with honest availability statuses."""
        result = tools.capabilities()
        if isinstance(result, dict):  # error dict
            return result
        return {"capabilities": result}

    def inspect_project_tool(project: str) -> dict[str, Any]:
        """Summarise a project manifest: source, regions, head_op, ops count."""
        return tools.inspect_project(project)

    def history_tool(project: str) -> dict[str, Any]:
        """List committed op records for a project."""
        result = tools.history(project)
        if isinstance(result, dict):  # error dict (success here is a list)
            return result
        return {"ops": result, "history": result, "count": len(result)}

    def import_image_tool(project: str, image: str, kind: str | None = None) -> dict[str, Any]:
        """Create a project from an image inside the workspace."""
        return tools.import_image(project, image, kind=kind)

    def import_manual_masks_tool(project: str, masks_json: Any) -> dict[str, Any]:
        """Import manual mask regions (workspace path, list, or object)."""
        return tools.import_manual_masks(project, masks_json)

    def analyse_tool(
        project: str,
        labels: list[str] | None = None,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Report regions, or run ML analysis for labels via an available segment provider."""
        return tools.analyse(project, labels=labels, provider=provider)

    def preview_recolour_tool(
        project: str,
        selector: dict[str, Any],
        target_hex: str,
        strength: float | None = None,
        feather_px: float | None = None,
    ) -> dict[str, Any]:
        """Preview a recolour without committing."""
        return tools.preview_recolour(
            project, selector, target_hex, strength=strength, feather_px=feather_px
        )

    def preview_warp_tool(
        project: str,
        selector: dict[str, Any],
        anchor: dict[str, Any],
        tip: dict[str, Any],
        target_tip: dict[str, Any],
        feather_px: float | None = None,
    ) -> dict[str, Any]:
        """Preview an axial warp without committing."""
        return tools.preview_warp(
            project, selector, anchor, tip, target_tip, feather_px=feather_px
        )

    def preview_fill_tool(
        project: str,
        selector: dict[str, Any],
        feather_px: float | None = None,
        provider: str | None = None,
        prompt: str | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
        steps: int | None = None,
        guidance: float | None = None,
    ) -> dict[str, Any]:
        """Preview a fill without committing (classical default; sd-inpaint generative)."""
        return tools.preview_fill(
            project, selector, feather_px=feather_px, provider=provider, prompt=prompt,
            negative_prompt=negative_prompt, seed=seed, steps=steps, guidance=guidance,
        )

    def commit_preview_tool(project: str, result_id: str,
                            confirm_degraded: bool = False) -> dict[str, Any]:
        """Commit a pending preview result."""
        return tools.commit_preview(project, result_id,
                                    confirm_degraded=confirm_degraded)

    def discard_preview_tool(project: str, result_id: str) -> dict[str, Any]:
        """Discard a pending preview result."""
        return tools.discard_preview(project, result_id)

    def undo_tool(project: str) -> dict[str, Any]:
        """Move head_op one step back."""
        return tools.undo(project)

    def redo_tool(project: str) -> dict[str, Any]:
        """Move head_op one step forward."""
        return tools.redo(project)

    def export_image_tool(project: str, out_path: str) -> dict[str, Any]:
        """Write the current head image inside the workspace; return path+sha256."""
        return tools.export_image(project, out_path)

    def current_info_tool(project: str) -> dict[str, Any]:
        """Return head_op, source/current blob shas, and image size."""
        return tools.current_info(project)

    def accept_proposal_tool(project: str, proposal_id: str,
                             actor: str = "user") -> dict[str, Any]:
        """Accept a pending proposal, returning the new region summary."""
        return tools.accept_proposal(project, proposal_id, actor=actor)

    def revalidate_region_tool(project: str, region_id: str,
                               actor: str = "user") -> dict[str, Any]:
        """Clear a region's stale flag so it can be planned/executed again."""
        return tools.revalidate_region(project, region_id, actor=actor)

    def list_regions_tool(project: str) -> dict[str, Any]:
        """List all regions (accepted, superseded and deleted) as summaries."""
        result = tools.list_regions(project)
        if isinstance(result, dict):  # error dict (success here is a list)
            return result
        return {"regions": result, "count": len(result)}

    def create_region_tool(project: str, label: str, op: str,
                           params: dict[str, Any] | None = None,
                           actor: str = "user") -> dict[str, Any]:
        """Create a region by applying a mask op to an empty canvas mask."""
        return tools.create_region(project, label, op, params, actor=actor)

    def apply_mask_op_tool(project: str, region_id: str, op: str,
                           params: dict[str, Any] | None = None,
                           actor: str = "user") -> dict[str, Any]:
        """Apply a mask op (brush/grow/invert/union/...) minting a derived region."""
        return tools.apply_mask_op(project, region_id, op, params, actor=actor)

    def rename_region_tool(project: str, region_id: str, label: str,
                           actor: str = "user") -> dict[str, Any]:
        """Rename a region (new record superseding the old one)."""
        return tools.rename_region(project, region_id, label, actor=actor)

    def delete_region_tool(project: str, region_id: str,
                           actor: str = "user") -> dict[str, Any]:
        """Mark a region deleted."""
        return tools.delete_region(project, region_id, actor=actor)

    def duplicate_region_tool(project: str, region_id: str,
                              actor: str = "user") -> dict[str, Any]:
        """Duplicate a region's mask under a new region id."""
        return tools.duplicate_region(project, region_id, actor=actor)

    def set_region_visible_tool(project: str, region_id: str, visible: bool,
                                actor: str = "user") -> dict[str, Any]:
        """Set a region's visibility flag."""
        return tools.set_region_visible(project, region_id, visible, actor=actor)

    for fn, name in [
        (capabilities_tool, "capabilities"),
        (inspect_project_tool, "inspect_project"),
        (history_tool, "history"),
        (import_image_tool, "import_image"),
        (import_manual_masks_tool, "import_manual_masks"),
        (analyse_tool, "analyse"),
        (preview_recolour_tool, "preview_recolour"),
        (preview_warp_tool, "preview_warp"),
        (preview_fill_tool, "preview_fill"),
        (commit_preview_tool, "commit_preview"),
        (discard_preview_tool, "discard_preview"),
        (undo_tool, "undo"),
        (redo_tool, "redo"),
        (export_image_tool, "export_image"),
        (current_info_tool, "current_info"),
        (accept_proposal_tool, "accept_proposal"),
        (revalidate_region_tool, "revalidate_region"),
        (list_regions_tool, "list_regions"),
        (create_region_tool, "create_region"),
        (apply_mask_op_tool, "apply_mask_op"),
        (rename_region_tool, "rename_region"),
        (delete_region_tool, "delete_region"),
        (duplicate_region_tool, "duplicate_region"),
        (set_region_visible_tool, "set_region_visible"),
    ]:
        _register_tool(server, fn, name)
    return server


def create_server(workspace: str | Path, name: str = "sement") -> Any:
    """Build an MCP server (mcp 2.x ``MCPServer``, v1 ``FastMCP`` fallback)."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:  # mcp<2
        from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

    server = MCPServer(name)
    register_tools(server, workspace)
    return server


build_server = create_server
make_server = create_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sement-mcp")
    parser.add_argument("--workspace", required=True, help="workspace directory (all paths confined to it)")
    args = parser.parse_args(argv)
    ws = _ws(args.workspace)
    if not ws.is_dir():
        print(
            json.dumps({"error_code": "E_INVALID_PATH", "message": f"workspace not found: {args.workspace!r}"}),
            file=sys.stderr,
        )
        return 2
    server = create_server(ws)
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
