#!/usr/bin/env python3
"""E1 segmentation kill-experiment spike (zero-shot smoke, no ground truth).

Stage 1: Grounding DINO tiny text -> top box per prompt.
Stage 2: SAM 2.1 (transformers Sam2) box -> mask. Falls back to the official
facebookresearch/sam2 predictor only if the transformers path fails to load.

Writes <out>/results.json and <out>/<stem>_overlay.png per image.
No ground-truth masks exist here: results are smoke evidence, not IoU.
"""
import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

GDINO_ID = "IDEA-Research/grounding-dino-tiny"
SAM2_ID = "facebook/sam2.1-hiera-small"
SAM2_FALLBACK_CKPT = "/tmp/opencode/sam2.1_hiera_small.pt"
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
           (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230)]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def peak_mb(dev):
    return round(torch.cuda.max_memory_allocated() / 1e6, 1) if dev == "cuda" else None


def reset_peak(dev):
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def discover(samples: Path):
    """(entries, provenance) where entries = [{file, path, kind}]."""
    prov_path = samples / "provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else []
    by_file = {p["file"]: p for p in prov}
    files = [p["file"] for p in prov if (samples / p["file"]).exists()]
    if not files:
        files = sorted(p.name for p in samples.iterdir()
                       if p.is_file() and p.suffix.lower() in EXTS)
    entries = []
    for f in files:
        kind = by_file.get(f, {}).get("kind", "")
        if not kind:
            kind = "photo" if f.startswith("photo") else "synthetic_flat"
        entries.append({"file": f, "path": str(samples / f), "kind": kind})
    return entries, prov


def prompts_for(entry, override):
    if override:
        return override
    whole = "person" if entry["kind"] == "photo" else "character"
    return ["hair", "face", "upper clothing", "arm", whole]


def move_inputs(inputs, dev, dtype=None):
    out = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            # processors emit float32 pixels; fp16 models reject the mismatch
            out[k] = v.to(dev, dtype) if dtype and v.is_floating_point() \
                else v.to(dev)
        else:
            out[k] = v
    return out


def run_gdino(entries, prompt_map, dev, threshold):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    dtype = torch.float16 if dev == "cuda" else torch.float32
    reset_peak(dev)
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained(GDINO_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        GDINO_ID, dtype=dtype).to(dev).eval()
    detections = {}  # file -> list of per-prompt dicts
    for e in entries:
        img = Image.open(e["path"]).convert("RGB")
        dets = []
        for prompt in prompt_map[e["file"]]:
            sync(dev)
            ts = time.perf_counter()
            # GDINO phrase grounding needs a trailing period:
            # "person." scored 0.925 vs "person" 0.044 on photo_man (probe).
            sent = prompt if prompt.endswith(".") else prompt + "."
            inputs = move_inputs(
                proc(text=sent, images=img, return_tensors="pt"), dev, dtype)
            with torch.no_grad():
                out = model(**inputs)
            res = proc.post_process_grounded_object_detection(
                out, threshold=threshold, text_threshold=threshold,
                target_sizes=[img.size[::-1]])[0]
            sync(dev)
            lat = round(time.perf_counter() - ts, 4)
            boxes = res["boxes"]
            scores = res["scores"]
            labels = [str(x) for x in
                      (res.get("text_labels") or res.get("labels") or [])]
            if len(boxes) == 0:
                dets.append({"prompt": prompt, "sent_text": sent,
                             "score": None, "box": None,
                             "n_detections": 0, "gdino_latency_s": lat,
                             "label": None})
            else:
                i = int(torch.argmax(scores))
                dets.append({
                    "prompt": prompt, "sent_text": sent,
                    "score": round(float(scores[i]), 4),
                    "box": [round(float(x), 1) for x in boxes[i].tolist()],
                    "n_detections": len(boxes),
                    "gdino_latency_s": lat,
                    "label": labels[i] if i < len(labels) else None,
                    "all_scores": [round(float(x), 4) for x in scores.tolist()],
                })
            print(f"[gdino] {e['file']} {prompt!r} "
                  f"score={dets[-1]['score']} lat={lat}s", flush=True)
        detections[e["file"]] = dets
    sync(dev)
    stage = {"latency_s": round(time.perf_counter() - t0, 3),
             "peak_vram_mb": peak_mb(dev), "model": GDINO_ID,
             "dtype": str(dtype), "threshold": threshold}
    del model, proc
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return detections, stage


def clip_box(box, img):
    w, h = img.size
    return [max(0.0, min(float(box[0]), w)), max(0.0, min(float(box[1]), h)),
            max(0.0, min(float(box[2]), w)), max(0.0, min(float(box[3]), h))]


def run_sam(entries, detections, prompt_map, dev, ckpt):
    """Returns (masks_by_file_prompt, stage_dict, path_used_str)."""
    masks = {f: {} for f in detections}  # file -> prompt -> dict or None
    reset_peak(dev)
    t0 = time.perf_counter()
    path_used = "transformers:facebook/sam2.1-hiera-small"
    try:
        from transformers import Sam2Model, Sam2Processor
        dtype = torch.float16 if dev == "cuda" else torch.float32
        proc = Sam2Processor.from_pretrained(SAM2_ID)
        model = Sam2Model.from_pretrained(SAM2_ID, dtype=dtype).to(dev).eval()

        def predict(img, box):
            sync(dev); ts = time.perf_counter()
            inputs = proc(images=img, input_boxes=[[list(box)]],
                          return_tensors="pt")
            inputs = move_inputs(inputs, dev, dtype)
            with torch.no_grad():
                out = model(**inputs, multimask_output=False)
            m = proc.post_process_masks(out.pred_masks.cpu(),
                                        original_sizes=[img.size[::-1]])[0]
            m = np.asarray(m)
            if m.ndim == 4:
                m = m[0, 0]
            elif m.ndim == 3:
                m = m[0]
            iou = None
            scores = getattr(out, "iou_scores", None)
            if scores is not None and scores.numel():
                iou = round(float(scores.cpu().flatten()[0]), 4)
            sync(dev)
            return m.astype(bool), iou, round(time.perf_counter() - ts, 4)

        for e in entries:
            img = Image.open(e["path"]).convert("RGB")
            for d in detections[e["file"]]:
                if d["box"] is None:
                    masks[e["file"]][d["prompt"]] = None
                    continue
                mask, iou, lat = predict(img, clip_box(d["box"], img))
                masks[e["file"]][d["prompt"]] = {
                    "mask": mask, "predicted_iou": iou, "sam_latency_s": lat}
                print(f"[sam] {e['file']} {d['prompt']!r} "
                      f"area={int(mask.sum())} iou={iou} lat={lat}s", flush=True)
        del model, proc
    except Exception as exc:  # transformers path failed -> official sam2 pkg
        path_used = f"transformers FAILED ({type(exc).__name__}: {exc}); "
        print(f"[sam] transformers path failed: {exc!r}", flush=True)
        from sam2.build_sam import build_sam2  # official git package
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        dtype = torch.float16 if dev == "cuda" else torch.float32
        cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
        predictor = SAM2ImagePredictor(build_sam2(cfg, ckpt, device=dev))
        path_used += f"official-git sam2 ckpt={ckpt}"
        for e in entries:
            img = Image.open(e["path"]).convert("RGB")
            predictor.set_image(np.asarray(img))
            for d in detections[e["file"]]:
                if d["box"] is None:
                    masks[e["file"]][d["prompt"]] = None
                    continue
                sync(dev); ts = time.perf_counter()
                ms, scores, _ = predictor.predict(
                    box=np.asarray(clip_box(d["box"], img)), multimask_output=False)
                sync(dev)
                masks[e["file"]][d["prompt"]] = {
                    "mask": np.asarray(ms[0]).astype(bool),
                    "predicted_iou": round(float(scores[0]), 4),
                    "sam_latency_s": round(time.perf_counter() - ts, 4)}
                print(f"[sam-official] {e['file']} {d['prompt']!r}", flush=True)
    sync(dev)
    stage = {"latency_s": round(time.perf_counter() - t0, 3),
             "peak_vram_mb": peak_mb(dev), "path": path_used}
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return masks, stage


def mask_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def overlay(img, dets_with_masks):
    out = img.convert("RGB")
    arr = np.asarray(out).astype(np.float32)
    for i, (d, m) in enumerate(dets_with_masks):
        if m is None:
            continue
        color = np.array(PALETTE[i % len(PALETTE)], dtype=np.float32)
        sel = m["mask"]
        arr[sel] = 0.55 * arr[sel] + 0.45 * color
    out = Image.fromarray(arr.astype(np.uint8))
    draw = ImageDraw.Draw(out)
    for i, (d, m) in enumerate(dets_with_masks):
        if d["box"] is None:
            continue
        color = PALETTE[i % len(PALETTE)]
        x0, y0, x1, y1 = d["box"]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        draw.text((x0 + 4, max(0, y0 - 14)), f"{d['prompt']} {d['score']}",
                  fill=color)
    return out


def main():
    ap = argparse.ArgumentParser(description="E1 GDINO+SAM2 smoke spike")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", nargs="+", default=None,
                    help="override prompt list for every image")
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--sam2-checkpoint", default=SAM2_FALLBACK_CKPT,
                    help="official sam2 ckpt (fallback path only)")
    ap.add_argument("--resume", action="store_true",
                    help="reuse existing gdino_cache.json/results.json in out")
    args = ap.parse_args()

    samples, out = Path(args.samples), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries, prov = discover(samples)
    if not entries:
        raise SystemExit(f"no images in {samples}")
    prompt_map = {e["file"]: prompts_for(e, args.prompts) for e in entries}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} torch={torch.__version__} "
          f"cuda={torch.version.cuda} images={[e['file'] for e in entries]}",
          flush=True)

    cache_path = out / "gdino_cache.json"
    results_path = out / "results.json"
    prev = {}
    if args.resume and results_path.exists():
        prev = {r["file"]: r for r in
                json.loads(results_path.read_text()).get("results", [])}

    # ---- Stage 1: Grounding DINO ----
    if args.resume and cache_path.exists():
        gd = json.loads(cache_path.read_text())
        detections, gdino_stage = gd["detections"], gd["stage"]
        gdino_stage = {**gdino_stage, "cached": True}
        print("[gdino] loaded cache", flush=True)
    else:
        detections, gdino_stage = run_gdino(
            entries, prompt_map, dev, args.threshold)
        save_json(cache_path, {"detections": detections, "stage": gdino_stage})

    # ---- Stage 2: SAM 2.1 ----
    todo = [e for e in entries
            if not (e["file"] in prev and prev[e["file"]].get("complete"))]
    masks = {f: {} for f in detections}
    sam_stage = {"path": "cached (resume)", "latency_s": 0.0,
                 "peak_vram_mb": None} if not todo else None
    if todo:
        todo_masks, sam_stage = run_sam(
            todo, detections, prompt_map, dev, args.sam2_checkpoint)
        masks.update(todo_masks)

    # ---- Assemble + overlays ----
    results = []
    for e in entries:
        if e["file"] in prev and e["file"] not in [t["file"] for t in todo]:
            results.append(prev[e["file"]])
            continue
        img = Image.open(e["path"]).convert("RGB")
        dets = []
        pairs = []
        for d in detections[e["file"]]:
            m = masks.get(e["file"], {}).get(d["prompt"])
            rec = {**d,
                   "mask_area_px": int(m["mask"].sum()) if m else None,
                   "mask_bbox_xyxy": mask_bbox(m["mask"]) if m else None,
                   "predicted_iou": m["predicted_iou"] if m else None,
                   "sam_latency_s": m["sam_latency_s"] if m else None}
            dets.append(rec)
            pairs.append((d, m))
        overlay(img, pairs).save(out / f"{Path(e['file']).stem}_overlay.png")
        results.append({"file": e["file"], "kind": e["kind"],
                        "width": img.size[0], "height": img.size[1],
                        "complete": True, "detections": dets})
        meta = {"generated_at": now(), "torch": torch.__version__,
                "cuda_version": torch.version.cuda, "device": dev,
                "gpu": (torch.cuda.get_device_name(0) if dev == "cuda"
                        else None),
                "gdino": GDINO_ID, "threshold": args.threshold,
                "gdino_stage": gdino_stage, "sam_stage": sam_stage,
                "provenance": prov,
                "note": "Smoke only: no ground-truth masks, no IoU computed."}
        save_json(results_path, {"meta": meta, "results": results})

    meta = {"generated_at": now(), "torch": torch.__version__,
            "cuda_version": torch.version.cuda, "device": dev,
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
            "gdino": GDINO_ID, "threshold": args.threshold,
            "gdino_stage": gdino_stage, "sam_stage": sam_stage,
            "provenance": prov,
            "note": "Smoke only: no ground-truth masks, no IoU computed."}
    save_json(results_path, {"meta": meta, "results": results})

    print("\n== summary ==")
    print(f"gdino stage: {gdino_stage}\nsam stage: {sam_stage}")
    for r in results:
        for d in r["detections"]:
            print(f"{r['file']:18s} {r['kind']:15s} {d['prompt']:15s} "
                  f"score={d['score']} area={d['mask_area_px']} "
                  f"iou={d['predicted_iou']} "
                  f"gdino={d['gdino_latency_s']}s sam={d['sam_latency_s']}s")
    print(f"wrote {results_path} + overlays in {out}")


if __name__ == "__main__":
    main()
