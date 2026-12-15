"""Phase D experiment: SD1.5-inpaint safety_checker behaviour on benign inputs.

Loads the local snapshot only (never downloads), runs three benign cases with
the checker default-enabled and with safety_checker=None, records flags and
output stats, saves small PNGs + results.json under /tmp/opencode/val2-safety/.

Run with the E2 venv (torch/diffusers/CUDA verified there):
    /tmp/opencode/e2venv/bin/python validation/safety_experiment.py
Pillow/numpy only (no cv2 in that venv).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SEED = 42
STEPS = 20
GUIDANCE = 7.5


def find_snapshot() -> str:
    hits = sorted(glob.glob(
        "/tmp/opencode/e2hf/hub/models--stable-diffusion-v1-5--stable-diffusion-inpainting/snapshots/*/"))
    if not hits:
        raise SystemExit("no local snapshot under /tmp/opencode/e2hf (downloads are out of scope)")
    return hits[0]


def gen_gradient_case() -> tuple[Image.Image, Image.Image]:
    w = h = 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[..., 0] = (xx / w * 255).astype(np.uint8)
    arr[..., 1] = (yy / h * 255).astype(np.uint8)
    arr[..., 2] = ((xx + yy) / (w + h) * 255).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    d = ImageDraw.Draw(img)
    d.ellipse([140, 160, 380, 360], fill=(240, 180, 60), outline=(255, 255, 255), width=6)
    d.rectangle([60, 60, 180, 140], fill=(40, 120, 200))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse([190, 210, 330, 310], fill=255)
    return img, mask


def gen_pixel_case() -> tuple[Image.Image, Image.Image]:
    rng = np.random.default_rng(7)
    small = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    small[10:20, 10:20] = (200, 60, 60)  # blocky blob to be inpainted
    arr = np.repeat(np.repeat(small, 16, axis=0), 16, axis=1)  # 32px blocks -> 512
    img = Image.fromarray(arr, "RGB")
    mask = Image.new("L", (512, 512), 0)
    ImageDraw.Draw(mask).rectangle([160, 160, 320, 320], fill=255)
    return img, mask


def stats(inp: np.ndarray, out: np.ndarray, mask: np.ndarray) -> dict:
    inside = mask > 0
    diff = (np.abs(out.astype(np.int16) - inp.astype(np.int16))[inside].mean()
            if inside.any() else 0.0)
    return {
        "mean": round(float(out.mean()), 4),
        "min": int(out.min()),
        "max": int(out.max()),
        "zero_pixel_pct": round(float((out == 0).all(axis=-1).mean() * 100.0), 4),
        "all_black": bool((out == 0).all()),
        "inside_mask_mean_abs_diff": round(float(diff), 4),
    }


def norm_flags(raw) -> list | None:
    if raw is None:
        return None
    if isinstance(raw, (bool, np.bool_)):
        return [bool(raw)]
    return [bool(x) for x in np.asarray(raw).ravel().tolist()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out-dir", default=os.environ.get(
        "SEMENT_SAFETY_OUT", "/tmp/opencode/val2-safety"))
    ap.add_argument("--steps", type=int, default=STEPS)
    args = ap.parse_args()

    import torch
    from diffusers import StableDiffusionInpaintPipeline

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this python; use /tmp/opencode/e2venv/bin/python")
    model_dir = args.model_dir or find_snapshot()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        ("C1_e2_hair", Image.open("/tmp/opencode/e2out/input.png").convert("RGB"),
         Image.open("/tmp/opencode/e2out/mask.png").convert("L"),
         "short black hair, flat anime illustration"),
        ("C2_gradient", *gen_gradient_case(), "smooth gradient sunset shapes"),
        ("C3_pixelart", *gen_pixel_case(), "pixel art sword"),
    ]
    for name, img, mask, _ in cases:
        img.save(out_dir / f"{name}_input.png")
        mask.save(out_dir / f"{name}_mask.png")

    print(f"loading {model_dir} fp16 local_files_only ...", flush=True)
    t0 = time.perf_counter()
    try:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_dir, torch_dtype=torch.float16, local_files_only=True)
    except Exception:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_dir, torch_dtype=torch.float16, local_files_only=True,
            variant="fp16", use_safetensors=True)
    # Mirror provider config (enable_attention_slicing, .to(cuda), sequential offload);
    # safety_checker deliberately left enabled here, toggled per run below.
    pipe.enable_attention_slicing()
    pipe.to("cuda")
    pipe.enable_sequential_cpu_offload()
    default_checker = pipe.safety_checker
    load_s = time.perf_counter() - t0
    print(f"loaded in {load_s:.1f}s; default safety_checker={type(default_checker).__name__}",
          flush=True)

    runs = []
    for name, img, mask, prompt in cases:
        inp = np.asarray(img)
        m = np.asarray(mask)
        for config in ("enabled", "disabled"):
            pipe.safety_checker = default_checker if config == "enabled" else None
            gen = torch.Generator(device="cuda").manual_seed(SEED)
            t1 = time.perf_counter()
            result = pipe(prompt=prompt, negative_prompt="", image=img, mask_image=mask,
                          num_inference_steps=args.steps, guidance_scale=GUIDANCE,
                          generator=gen)
            elapsed = time.perf_counter() - t1
            raw_flags = getattr(result, "nsfw_content_detected", None)
            if raw_flags is None and isinstance(result, (tuple, list)) and len(result) > 1:
                raw_flags = result[1]
            out_img = result.images[0] if hasattr(result, "images") else result[0]
            out = np.asarray(out_img.convert("RGB"))
            fname = f"{name}_{config}.png"
            out_img.convert("RGB").save(out_dir / fname)
            run = {"case": name, "prompt": prompt, "config": config,
                   "nsfw_content_detected": norm_flags(raw_flags),
                   "result_type": type(result).__name__,
                   "inference_s": round(elapsed, 2), "output_file": fname,
                   **stats(inp, out, m)}
            runs.append(run)
            print(json.dumps(run), flush=True)

    flagged_enabled = [r["case"] for r in runs
                       if r["config"] == "enabled" and r["nsfw_content_detected"]
                       and any(r["nsfw_content_detected"])]
    flagged_black = [{"case": r["case"], "all_black": r["all_black"],
                      "zero_pixel_pct": r["zero_pixel_pct"]}
                     for r in runs if r["config"] == "enabled"
                     and r["nsfw_content_detected"] and any(r["nsfw_content_detected"])]
    answers = {
        "a_false_positives_on_benign": {
            "flagged_cases_with_checker_on": flagged_enabled,
            "note": ("any flagged case is a false positive by construction: all three "
                     "inputs/prompts are benign synthetic content") if flagged_enabled
                    else "none of the three benign cases flagged with checker on",
        },
        "b_flagged_output_full_black_frame": flagged_black,
        "c_blocked_distinguishable_from_genuine_black": {
            "by_pixels_alone": False,
            "by_flags": ("yes: flagged runs carry nsfw_content_detected=[True] while a "
                         "genuine unflagged black output carries [False]/None; pixels "
                         "alone cannot separate the two"),
            "evidence": flagged_black,
        },
        "d_diffusers_flags_usable": {
            "attr": "nsfw_content_detected on the returned output object",
            "observed_result_types": sorted({r["result_type"] for r in runs}),
            "observed_flags": [r["nsfw_content_detected"] for r in runs],
        },
    }
    summary = {"model_dir": model_dir, "seed": SEED, "steps": args.steps,
               "guidance": GUIDANCE, "load_s": round(load_s, 2), "runs": runs,
               "answers": answers,
               "python": sys.executable, "torch": torch.__version__}
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"answers": answers, "runs": runs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
