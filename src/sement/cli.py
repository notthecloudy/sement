from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .engine import Engine, decode_image, encode_png
from .registry import capabilities_dict
from .schema import NoTargetError, SementError
from .store import init_project, load_project


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _err_payload(exc: BaseException) -> dict:
    code = getattr(exc, "code", None) or exc.__class__.__name__
    return {"code": code, "error": str(exc)}


def _parse_point(text: str) -> dict:
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 2:
        raise ValueError(f"point must be 'x,y', got {text!r}")
    vals = []
    for p in parts:
        f = float(p)
        vals.append(int(f) if f.is_integer() else f)
    return {"x": vals[0], "y": vals[1]}


def _xy(text: str) -> list:
    pt = _parse_point(text)
    return [pt["x"], pt["y"]]


def _parse_points(text: str) -> list[list]:
    return [_xy(part) for part in str(text).split(";") if part.strip()]


def _actor_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--actor", default="user")


def _mask_op_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--points", default=None, help="'x,y;x,y;...' point list")
    p.add_argument("--radius", type=int, default=None)
    p.add_argument("--erase", action="store_true")
    p.add_argument("--px", type=int, default=None)
    p.add_argument("--p1", default=None, help="'x,y'")
    p.add_argument("--p2", default=None, help="'x,y'")
    p.add_argument("--center", default=None, help="'x,y'")
    p.add_argument("--axes", default=None, help="'rx,ry'")
    p.add_argument("--other", dest="other", default=None,
                   help="other region id (union/intersect/subtract)")


def _mask_params_from_args(args) -> dict:
    params: dict = {}
    if getattr(args, "points", None):
        params["points"] = _parse_points(args.points)
    if getattr(args, "radius", None) is not None:
        params["radius"] = args.radius
    if getattr(args, "erase", False):
        params["erase"] = True
    if getattr(args, "px", None) is not None:
        params["px"] = args.px
    if getattr(args, "p1", None):
        params["p1"] = _xy(args.p1)
    if getattr(args, "p2", None):
        params["p2"] = _xy(args.p2)
    if getattr(args, "center", None):
        params["center"] = _xy(args.center)
    if getattr(args, "axes", None):
        params["axes"] = _xy(args.axes)
    if getattr(args, "other", None):
        params["other_region_id"] = args.other
    return params


def _region_summary(region) -> dict:
    return {
        "id": region.id,
        "label": region.label,
        "custom": bool(getattr(region, "custom", False)),
        "status": region.status,
        "stale": bool(getattr(region, "stale", False)),
        "visible": bool(getattr(region, "visible", True)),
        "bbox": list(region.bbox),
        "derived_from": list(getattr(region, "derived_from", []) or []),
        "character_id": region.character_id,
    }


def _affected_breakdown(engine, result) -> dict:
    """R4: requested-vs-actual affected info derivable from an existing
    engine Result (no engine changes, no invented numbers). Counts that
    are not carried on Result/metrics (e.g. vacated_count) stay absent."""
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


CREATE_OPS = ["brush", "polygon", "lasso", "rectangle", "ellipse"]
MASK_OPS = CREATE_OPS + [
    "grow", "contract", "feather", "invert", "union", "intersect",
    "subtract", "duplicate", "clear",
]


def _selector_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--region", dest="region", default=None, help="region id")
    p.add_argument("--label", dest="label", default=None, help="region label")
    p.add_argument("--character", dest="character_id", default=None, help="character id")
    p.add_argument("--confirm-low-confidence", action="store_true",
                   help="deprecated no-op: confidence no longer gates planning")
    p.add_argument("--provider", dest="provider_id", default=None)


def _preview_path(args, project_dir: Path) -> str | None:
    if getattr(args, "preview", None) is None:
        return None
    if args.preview == "__default__":
        return str(project_dir / "preview.png")
    return args.preview


def _run_op(args, project_dir: Path, request: dict) -> dict:
    engine = Engine(project_dir)
    result = engine.preview(request)
    preview_path = _preview_path(args, project_dir)
    committed = False
    if args.commit:
        engine.commit(result, confirm_degraded=bool(getattr(args, "confirm_degraded", False)))
        committed = True
    else:
        engine.save_pending(result)
        if preview_path is None:
            preview_path = str(project_dir / "preview.png")
    if preview_path is not None:
        data = engine.store.get_bytes(result.preview_blob)
        # preview blob is already PNG; decode/re-encode harmlessly via raw write
        out = Path(preview_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return {
        "result_id": result.result_id,
        "plan_id": result.plan_id,
        "plan_hash": result.plan_hash,
        "op": result.op_type,
        "region_id": result.region_id,
        "provider": result.actual_provider,
        "degraded": result.degraded,
        "metrics": result.metrics,
        "affected": _affected_breakdown(engine, result),
        "preview": preview_path,
        "committed": committed,
        "pending": not committed,
        "head_op": engine.manifest.head_op,
    }


def _dispatch_region(args, project_dir: Path) -> int:
    sub = args.region_command
    engine = Engine(project_dir)
    actor = getattr(args, "actor", "user") or "user"
    if sub == "inspect":
        region = engine.get_region(args.region_id)
        if region is None:
            raise NoTargetError(f"no region with id {args.region_id!r}")
        payload = _region_summary(region)
        payload.update({
            "mask_blob": region.mask_blob,
            "geometry_head_op": region.geometry_head_op,
            "scope": region.scope,
            "depth_rank": getattr(region, "depth_rank", 0),
            "occluded_by": list(getattr(region, "occluded_by", []) or []),
        })
        _print(payload)
        return 0
    if sub == "create":
        region = engine.create_region(
            args.label,
            {"op": args.op, "params": _mask_params_from_args(args)},
            actor=actor,
        )
        _print(_region_summary(region))
        return 0
    if sub == "rename":
        _print(_region_summary(engine.rename_region(
            args.region_id, args.label, actor=actor)))
        return 0
    if sub == "delete":
        _print(_region_summary(engine.delete_region(args.region_id, actor=actor)))
        return 0
    if sub == "duplicate":
        if getattr(args, "label", None):
            region = engine.apply_mask_op(
                args.region_id, "duplicate", {"label": args.label}, actor=actor)
        else:
            region = engine.duplicate_region(args.region_id, actor=actor)
        _print(_region_summary(region))
        return 0
    if sub == "set-visible":
        _print(_region_summary(engine.set_region_visible(
            args.region_id, bool(args.visible), actor=actor)))
        return 0
    raise ValueError(f"unknown region command {sub!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sement")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init")
    p.add_argument("project_dir")
    p.add_argument("image")
    p.add_argument("--kind", default="photo", choices=["photo", "anime", "render", "pixel_art"])
    p.add_argument("--rights-note", default="")

    p = sub.add_parser("import-masks")
    p.add_argument("project_dir")
    p.add_argument("masks_json")

    p = sub.add_parser("analyse")
    p.add_argument("project_dir")
    p.add_argument("--labels", required=True,
                   help='comma-separated labels, e.g. hair,face,"upper clothing"')
    p.add_argument("--provider", dest="provider_id", default="grounding-sam")
    p.add_argument("--threshold", type=float, default=0.25)

    p = sub.add_parser("inspect")
    p.add_argument("project_dir")

    sub.add_parser("capabilities")

    p = sub.add_parser("recolour")
    p.add_argument("project_dir")
    _selector_args(p)
    p.add_argument("--target", required=True)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--feather", type=float, default=2.0, dest="feather")
    p.add_argument("--commit", action="store_true")
    p.add_argument("--confirm-degraded", action="store_true",
                   help="allow committing a degraded preview")
    p.add_argument("--preview", nargs="?", const="__default__", default=None)

    p = sub.add_parser("warp")
    p.add_argument("project_dir")
    _selector_args(p)
    p.add_argument("--anchor", required=True)
    p.add_argument("--tip", required=True)
    p.add_argument("--target-tip", required=True)
    p.add_argument("--feather", type=float, default=3.0, dest="feather")
    p.add_argument("--commit", action="store_true")
    p.add_argument("--confirm-degraded", action="store_true",
                   help="allow committing a degraded preview")
    p.add_argument("--preview", nargs="?", const="__default__", default=None)

    p = sub.add_parser("fill")
    p.add_argument("project_dir")
    _selector_args(p)
    p.add_argument("--feather", type=float, default=2.0, dest="feather")
    # SD generative params: unset -> provider defaults (prompt required by
    # sd-inpaint provider); only provided values are threaded through.
    p.add_argument("--prompt", default=None)
    p.add_argument("--negative-prompt", dest="negative_prompt", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--guidance", type=float, default=None)
    p.add_argument("--commit", action="store_true")
    p.add_argument("--confirm-degraded", action="store_true",
                   help="allow committing a degraded preview")
    p.add_argument("--preview", nargs="?", const="__default__", default=None)

    p = sub.add_parser("commit")
    p.add_argument("project_dir")
    p.add_argument("--result", required=True)
    p.add_argument("--confirm-degraded", action="store_true",
                   help="allow committing a degraded preview")

    p = sub.add_parser("verify")
    p.add_argument("project_dir")

    p = sub.add_parser("gc")
    p.add_argument("project_dir")
    p.add_argument("--apply", action="store_true",
                   help="delete candidate blobs (default: dry-run list only)")

    p = sub.add_parser("discard")
    p.add_argument("project_dir")
    p.add_argument("--result", required=True)

    p = sub.add_parser("undo")
    p.add_argument("project_dir")

    p = sub.add_parser("redo")
    p.add_argument("project_dir")

    p = sub.add_parser("export")
    p.add_argument("project_dir")
    p.add_argument("out")

    p = sub.add_parser("history")
    p.add_argument("project_dir")

    p = sub.add_parser("accept")
    p.add_argument("project_dir")
    p.add_argument("proposal_id")
    p.add_argument("--label", default=None)
    _actor_arg(p)

    p = sub.add_parser("revalidate")
    p.add_argument("project_dir")
    p.add_argument("region_id")
    _actor_arg(p)

    p = sub.add_parser("regions")
    p.add_argument("project_dir")
    p.add_argument("--all", dest="all_regions", action="store_true",
                   help="include superseded/deleted regions (default: accepted only)")

    rp = sub.add_parser("region")
    rsub = rp.add_subparsers(dest="region_command", required=True)

    p = rsub.add_parser("inspect")
    p.add_argument("project_dir")
    p.add_argument("region_id")

    p = rsub.add_parser("create")
    p.add_argument("project_dir")
    p.add_argument("--label", required=True)
    p.add_argument("--op", required=True, choices=CREATE_OPS)
    _mask_op_args(p)
    _actor_arg(p)

    p = rsub.add_parser("rename")
    p.add_argument("project_dir")
    p.add_argument("region_id")
    p.add_argument("--label", required=True)
    _actor_arg(p)

    p = rsub.add_parser("delete")
    p.add_argument("project_dir")
    p.add_argument("region_id")
    _actor_arg(p)

    p = rsub.add_parser("duplicate")
    p.add_argument("project_dir")
    p.add_argument("region_id")
    p.add_argument("--label", default=None)
    _actor_arg(p)

    p = rsub.add_parser("set-visible")
    p.add_argument("project_dir")
    p.add_argument("region_id")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--visible", action="store_true", dest="visible")
    grp.add_argument("--hidden", action="store_false", dest="visible")
    _actor_arg(p)

    p = sub.add_parser("mask")
    p.add_argument("project_dir")
    p.add_argument("region_id")
    p.add_argument("--op", required=True, choices=MASK_OPS)
    _mask_op_args(p)
    _actor_arg(p)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except SementError as e:
        print(json.dumps(_err_payload(e)), file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        print(json.dumps(_err_payload(e)), file=sys.stderr)
        return 1
    except Exception as e:  # last resort: still JSON + nonzero
        print(json.dumps(_err_payload(e)), file=sys.stderr)
        return 1


def _dispatch(args) -> int:
    cmd = args.command

    if cmd == "capabilities":
        _print(capabilities_dict())
        return 0

    project_dir = Path(args.project_dir)

    if cmd == "init":
        manifest = init_project(project_dir, args.image, kind=args.kind,
                                rights_note=args.rights_note)
        _print({
            "project_id": manifest.project_id,
            "project_dir": str(project_dir),
            "source": manifest.source.model_dump(mode="json"),
            "head_op": manifest.head_op,
        })
        return 0

    if cmd == "inspect":
        manifest = load_project(project_dir)
        _print(manifest.model_dump(by_alias=True, mode="json"))
        return 0

    if cmd == "import-masks":
        engine = Engine(project_dir)
        regions = engine.import_masks(args.masks_json)
        _print([{
            "id": r.id, "label": r.label, "custom": r.custom,
            "character_id": r.character_id, "bbox": r.bbox,
            "mask_blob": r.mask_blob,
        } for r in regions])
        return 0

    if cmd == "analyse":
        labels = [p.strip() for p in args.labels.split(",") if p.strip()]
        engine = Engine(project_dir)
        result = engine.analyse(labels, provider_id=args.provider_id,
                                threshold=args.threshold)
        _print({
            "proposals": [{
                "id": r.id, "prompt": r.prompt, "label": r.label,
                "confidence": r.confidence.model_dump(mode="json"),
                "bbox": r.bbox, "source_head_op": r.source_head_op,
            } for r in result["proposals"]],
            "provider": result["provider"],
            "warnings": result["warnings"],
        })
        return 0

    if cmd == "recolour":
        request = {
            "op": "color", "region_id": args.region, "label": args.label,
            "character_id": args.character_id,
            "provider_id": args.provider_id,
            "params": {
                "target_hex": args.target, "strength": args.strength,
                "feather_px": args.feather,
            },
        }
        _print(_run_op(args, project_dir, request))
        return 0

    if cmd == "warp":
        request = {
            "op": "warp", "region_id": args.region, "label": args.label,
            "character_id": args.character_id,
            "provider_id": args.provider_id,
            "params": {
                "anchor": _parse_point(args.anchor),
                "tip": _parse_point(args.tip),
                "target_tip": _parse_point(args.target_tip),
                "feather_px": args.feather,
                "hole_fill": "classical",
            },
        }
        _print(_run_op(args, project_dir, request))
        return 0

    if cmd == "fill":
        fill_params = {"feather_px": args.feather}
        for key in ("prompt", "negative_prompt", "seed", "steps", "guidance"):
            value = getattr(args, key, None)
            if value is not None:
                fill_params[key] = value
        request = {
            "op": "fill", "region_id": args.region, "label": args.label,
            "character_id": args.character_id,
            "provider_id": args.provider_id,
            "params": fill_params,
        }
        _print(_run_op(args, project_dir, request))
        return 0

    if cmd == "commit":
        engine = Engine(project_dir)
        result = engine.load_pending(args.result)
        op = engine.commit(result, confirm_degraded=bool(args.confirm_degraded))
        _print({
            "committed": True, "result_id": result.result_id,
            "op_index": op.index, "type": op.type,
            "output_blob": op.output_blob, "head_op": engine.manifest.head_op,
        })
        return 0

    if cmd == "discard":
        engine = Engine(project_dir)
        result = engine.load_pending(args.result)
        engine.reject(result)
        _print({"discarded": True, "result_id": result.result_id,
                "head_op": engine.manifest.head_op})
        return 0

    if cmd == "undo":
        engine = Engine(project_dir)
        head = engine.undo()
        _print({"head_op": head})
        return 0

    if cmd == "redo":
        engine = Engine(project_dir)
        head = engine.redo()
        _print({"head_op": head})
        return 0

    if cmd == "export":
        engine = Engine(project_dir)
        arr = decode_image(engine.current_image_bytes())
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(encode_png(arr))
        _print({"out": str(out), "head_op": engine.manifest.head_op})
        return 0

    if cmd == "history":
        engine = Engine(project_dir)
        _print({"head_op": engine.manifest.head_op, "ops": engine.history()})
        return 0

    if cmd == "verify":
        engine = Engine(project_dir)
        report = engine.verify()
        _print(report)
        return 0 if report["ok"] else 1

    if cmd == "gc":
        engine = Engine(project_dir)
        report = engine.gc(dry_run=not args.apply)
        _print(report)
        return 0

    if cmd == "accept":
        engine = Engine(project_dir)
        region = engine.accept_proposal(
            args.proposal_id, label=args.label,
            actor=getattr(args, "actor", "user") or "user")
        _print(_region_summary(region))
        return 0

    if cmd == "revalidate":
        engine = Engine(project_dir)
        region = engine.revalidate_region(
            args.region_id, actor=getattr(args, "actor", "user") or "user")
        _print(_region_summary(region))
        return 0

    if cmd == "regions":
        engine = Engine(project_dir)
        regions = engine.list_regions()
        if not args.all_regions:
            regions = [r for r in regions if r.status == "accepted"]
        _print([_region_summary(r) for r in regions])
        return 0

    if cmd == "region":
        return _dispatch_region(args, project_dir)

    if cmd == "mask":
        engine = Engine(project_dir)
        region = engine.apply_mask_op(
            args.region_id, args.op, _mask_params_from_args(args),
            actor=getattr(args, "actor", "user") or "user")
        _print(_region_summary(region))
        return 0

    raise ValueError(f"unknown command {cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
