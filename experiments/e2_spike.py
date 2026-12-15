#!/usr/bin/env python3
"""E2 generative-fill kill-experiment spike (NOT production code).

Local experiment only. Model weights are downloaded to HF_HOME (outside the
repo) at runtime. stable-diffusion-v1-5/stable-diffusion-inpainting is
CreativeML OpenRAIL-M; any production use is user-download-only per ADR-0001.
No weights are committed to this repo.

Usage:
    HF_HOME=/tmp/opencode/e2hf python experiments/e2_spike.py --out /tmp/opencode/e2out

Prints a single JSON summary line/object to stdout. Progress goes to stderr.
"""
import argparse
import json
import os
import sys
import time

# Keep weights/caches out of the repo even if the caller forgets HF_HOME.
os.environ.setdefault("HF_HOME", "/tmp/opencode/e2hf")

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
PROMPT = "short black hair, flat anime illustration"
NEGATIVE_PROMPT = "blurry, deformed"
GUIDANCE = 7.5
SIZE = 512


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def make_inputs(out_dir: str):
    """Synthetic 512x512 flat face + hair-region mask. Returns (image, mask) paths."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (SIZE, SIZE), (235, 220, 200))  # flat warm background
    d = ImageDraw.Draw(img)

    # Shoulders / shirt (bottom)
    d.rectangle([96, 400, 416, 512], fill=(90, 120, 180))
    # Neck
    d.rectangle([226, 330, 286, 415], fill=(245, 205, 170))
    # Face: skin ellipse, no hair drawn yet (region to inpaint)
    d.ellipse([156, 150, 356, 420], fill=(250, 215, 180))
    # Ears
    d.ellipse([146, 270, 176, 330], fill=(250, 215, 180))
    d.ellipse([336, 270, 366, 330], fill=(250, 215, 180))
    # Eyes / brows / mouth (simple flat features, below hairline)
    d.ellipse([196, 280, 226, 305], fill=(30, 30, 30))
    d.ellipse([286, 280, 316, 305], fill=(30, 30, 30))
    d.arc([236, 335, 276, 365], start=15, end=165, fill=(160, 60, 60), width=4)
    # Chin shading hint
    d.arc([216, 360, 296, 410], start=20, end=160, fill=(220, 170, 130), width=3)

    # Label: synthetic test art (small, bottom-left, on shirt)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:  # older Pillow
        font = ImageFont.load_default()
    d.text((104, 484), "SYNTHETIC TEST", fill=(255, 255, 255), font=font)

    # Mask: white ellipse covering the hair region (top/sides of head), black elsewhere.
    mask = Image.new("L", (SIZE, SIZE), 0)
    md = ImageDraw.Draw(mask)
    md.ellipse([140, 110, 372, 290], fill=255)          # top hair mass
    md.ellipse([140, 240, 185, 360], fill=255)          # left side hair
    md.ellipse([327, 240, 372, 360], fill=255)          # right side hair

    in_path = os.path.join(out_dir, "input.png")
    mask_path = os.path.join(out_dir, "mask.png")
    img.save(in_path)
    mask.save(mask_path)
    return in_path, mask_path


def file_sizes(paths):
    out = {}
    for p in paths:
        try:
            out[os.path.basename(p)] = os.path.getsize(p)
        except OSError:
            out[os.path.basename(p)] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="E2 SD-inpainting kill-experiment spike")
    ap.add_argument("--out", required=True, help="output directory for input/mask/output PNGs")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--guidance", type=float, default=GUIDANCE)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    summary = {
        "loaded": False,
        "load_s": None,
        "inference_s": None,
        "peak_vram_mb": None,
        "peak_vram_load_mb": None,
        "offload_mode": None,
        "attention_slicing": True,
        "dtype": "fp16",
        "model_id": MODEL_ID,
        "license_note": "CreativeML OpenRAIL-M; production use user-download-only per ADR-0001",
        "prompt": PROMPT,
        "negative_prompt": NEGATIVE_PROMPT,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "cuda_available": None,
        "gpu_name": None,
        "inside_mean_abs_diff": None,
        "outside_mean_abs_diff": None,
        "inside_pixels": None,
        "outside_pixels": None,
        "files": {},
        "error": None,
    }

    in_path = mask_path = out_path = None
    t0 = time.time()
    try:
        import torch
        from PIL import Image

        summary["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            summary["gpu_name"] = torch.cuda.get_device_name(0)
            log(f"cuda ok: {summary['gpu_name']} "
                f"{torch.cuda.get_device_properties(0).total_memory // (1024*1024)} MiB")
        else:
            log("WARNING: CUDA not available")

        in_path, mask_path = make_inputs(args.out)
        image = Image.open(in_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # 6GB RTX 3050: no-offload does not obviously fit (SD1.5 fp16 UNet+VAE+TE
        # + activations at 512px/20 steps) -> sequential_cpu_offload from the start.
        offload_mode = "sequential_cpu_offload"

        from diffusers import StableDiffusionInpaintPipeline

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        log(f"loading {MODEL_ID} (fp16, {offload_mode}) ...")
        load_t0 = time.time()
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        pipe.enable_attention_slicing()
        # Sequential offload moves sub-models to CPU between calls; pipe stays on meta/cpu.
        pipe.enable_sequential_cpu_offload()
        summary["load_s"] = round(time.time() - load_t0, 3)
        summary["loaded"] = True
        summary["offload_mode"] = offload_mode
        if torch.cuda.is_available():
            summary["peak_vram_load_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        log(f"loaded in {summary['load_s']}s")

        gen = torch.Generator(
            device="cuda" if torch.cuda.is_available() else "cpu"
        ).manual_seed(args.seed)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        log(f"inference steps={args.steps} guidance={args.guidance} seed={args.seed} ...")
        inf_t0 = time.time()
        result = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=image,
            mask_image=mask,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=gen,
        )
        summary["inference_s"] = round(time.time() - inf_t0, 3)
        if torch.cuda.is_available():
            summary["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        log(f"inference done in {summary['inference_s']}s")

        out_path = os.path.join(args.out, "output.png")
        result.images[0].save(out_path)

        # Trivial sanity stat: mean abs diff input->output inside vs outside mask.
        import numpy as np

        inp = np.asarray(image).astype(np.int16)
        out_arr = np.asarray(result.images[0]).astype(np.int16)
        m = np.asarray(mask) > 127
        diff = np.abs(out_arr - inp).mean(axis=2)
        summary["inside_mean_abs_diff"] = round(float(diff[m].mean()), 3) if m.any() else None
        summary["outside_mean_abs_diff"] = round(float(diff[~m].mean()), 3) if (~m).any() else None
        summary["inside_pixels"] = int(m.sum())
        summary["outside_pixels"] = int((~m).sum())

    except Exception as exc:  # record exact failure in JSON, exit non-zero
        summary["error"] = f"{type(exc).__name__}: {exc}"
        log(f"ERROR: {summary['error']}")
    finally:
        paths = [p for p in (in_path, mask_path, out_path) if p]
        # Ensure input/mask listed even if generation of inputs failed midway.
        for name in ("input.png", "mask.png", "output.png"):
            p = os.path.join(args.out, name)
            if p not in paths and os.path.exists(p):
                paths.append(p)
        summary["files"] = file_sizes(paths)
        summary["total_s"] = round(time.time() - t0, 3)

    print(json.dumps(summary, indent=2))
    return 0 if summary["loaded"] and summary["error"] is None else 1


if __name__ == "__main__":
    sys.exit(main())
