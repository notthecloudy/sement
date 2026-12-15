#!/usr/bin/env python3
"""Programmatic ground-truth dataset generator (Phase A backbone, own work).

Builds exact visible-part masks by construction for three lanes:
  * render3d       -- Blender scenes. GT from a material-override pass:
                      every part object gets a unique flat emission colour,
                      one render, nearest-palette decode = visible masks
                      (occlusion-correct by construction). Also renders a
                      white silhouette pass (union sanity) and per-part
                      amodal renders for occluded parts (visible_fraction).
  * pixel_art      -- numpy/PIL layers on a native 64x96 grid, upscaled
                      NEAREST x8. Visible mask = layer minus layers above.
  * illustration_flat -- PIL polygons/layers at 640x960, same layer logic.

Masks are NEVER derived from any segmentation engine. Seeded/deterministic.

Usage:
  .venv/bin/python validation/gen_programmatic.py [--skip-blender] [--keep-work]
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "validation" / "data" / "programmatic"
MANIFEST_PATH = REPO / "validation" / "manifests" / "programmatic.json"
WORK_DIR = DATA_DIR / "_work"
SEED = 20261215
SOURCE = "project-generator validation/gen_programmatic.py (own work)"
LICENCE = "Apache-2.0 (project-generated asset)"
ANNOTATOR = "deterministic generator (silhouette/material-override pass)"
BW, BH = 512, 768  # blender + pixel output size


# ---------------------------------------------------------------- helpers
def C(rgb, a=255):
    return (rgb[0], rgb[1], rgb[2], a)


def save_rgb(img: Image.Image, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, format="PNG", optimize=True)


def save_mask(mask_bool: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    (Image.fromarray((mask_bool.astype(np.uint8)) * 255, mode="L")
     .save(path, format="PNG", optimize=True))


def seg(d, p1, p2, w, color):
    d.line([p1, p2], fill=color, width=w)
    r = w // 2
    for p in (p1, p2):
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=color)


def tube_px(d, pts, w, color):
    for a, b in zip(pts, pts[1:]):
        seg(d, a, b, w, color)


def new_layer(size, color=(0, 0, 0, 0)):
    return Image.new("RGBA", size, color)


def lerp2(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def part(label, layer, char_index=0, char_id="charA", part_id=None):
    return {"label": label, "character_index": char_index,
            "character_id": char_id, "layer": layer,
            "part_id": part_id or label}


def fmt_occluder(p, multi_char):
    return f"{p['character_id']}:{p['label']}" if multi_char else p["label"]


def assemble(parts, bg_img: Image.Image, scale=1):
    """Composite RGBA layers over bg. Returns (beauty PIL, results list).

    results[i] = {visible bool array (native res), visible_fraction,
                  occluded_by [labels of later layers overlapping amodal]}
    """
    beauty = bg_img.convert("RGBA").copy()
    for p in parts:
        beauty.paste(p["layer"], (0, 0), p["layer"])
    alphas = [np.asarray(p["layer"])[:, :, 3] > 0 for p in parts]
    multi = len({p["character_index"] for p in parts}) > 1
    results = []
    for i, p in enumerate(parts):
        above = np.zeros_like(alphas[i])
        occ = []
        for j in range(i + 1, len(parts)):
            inter = int((alphas[i] & alphas[j]).sum())
            if inter >= 4:
                occ.append(fmt_occluder(parts[j], multi))
            above |= alphas[j]
        vis = alphas[i] & ~above
        amodal = int(alphas[i].sum())
        results.append({
            "visible": vis,
            "visible_fraction": (round(float(vis.sum()) / amodal, 4)
                                 if amodal else 0.0),
            "occluded_by": occ,
        })
    if scale > 1:
        beauty = beauty.resize((beauty.width * scale, beauty.height * scale),
                               Image.NEAREST)
        for r in results:
            r["visible"] = np.asarray(
                Image.fromarray((r["visible"].astype(np.uint8)) * 255, mode="L")
                .resize((beauty.width, beauty.height), Image.NEAREST)) > 0
    return beauty.convert("RGB"), results


def write_entry(entry_id, category, beauty, bg_native, parts, assembled,
                difficulty, unusual, notes, gt_method, scale_for_clean=1):
    """Write image/clean/masks under DATA_DIR/<id>/ and return manifest entry."""
    sdir = DATA_DIR / entry_id
    rel = f"validation/data/programmatic/{entry_id}"
    save_rgb(beauty, sdir / "image.png")
    clean_rel = None
    if bg_native is not None:
        clean = bg_native
        if scale_for_clean > 1:
            clean = clean.resize((clean.width * scale_for_clean,
                                  clean.height * scale_for_clean), Image.NEAREST)
        save_rgb(clean.convert("RGB"), sdir / "clean_plate.png")
        clean_rel = f"{rel}/clean_plate.png"
    mparts = []
    multi = len({p["character_index"] for p in parts}) > 1
    for p, r in zip(parts, assembled):
        stem = p["part_id"]
        if multi:
            stem = f"{p['character_id']}_{stem}"
        mrel = f"{rel}/masks/{stem}.png"
        save_mask(r["visible"], sdir / "masks" / f"{stem}.png")
        mparts.append({
            "label": p["label"],
            "character_index": p["character_index"],
            "character_id": p["character_id"],
            "part_id": p["part_id"],
            "mask": mrel,
            "visible_fraction": r["visible_fraction"],
            "occluded_by": r["occluded_by"],
        })
    return {
        "id": entry_id,
        "category": category,
        "source": SOURCE,
        "licence": LICENCE,
        "image": f"{rel}/image.png",
        "width": beauty.width,
        "height": beauty.height,
        "n_characters": len({p["character_index"] for p in parts}),
        "parts": mparts,
        "unusual_anatomy": unusual,
        "difficulty": difficulty,
        "annotation_status": "programmatic_exact",
        "annotator": ANNOTATOR,
        "clean_plate": clean_rel,
        "gt_method": gt_method,
        "notes": notes,
    }


# ---------------------------------------------------------------- pixel art
PW, PH = 64, 96


def pixel_bg(seed, sky=(36, 42, 68), ground=(58, 64, 46)):
    img = Image.new("RGB", (PW, PH), sky)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 80, PW, PH], fill=ground)
    rng = random.Random(seed)
    for _ in range(26):  # stars / pebbles, seeded
        x, y = rng.randrange(PW), rng.randrange(76)
        d.point((x, y), fill=(220, 224, 240))
    for _ in range(10):
        x, y = rng.randrange(PW), rng.randrange(82, 95)
        d.ellipse([x, y, x + 2, y + 1], fill=(120, 124, 96))
    return img


def pixel_humanoid(cid, cidx, *, skin, cloth, pants, hair_c, hair_style="cap",
                   arm_left="down", arm_right="down", cx=32):
    """Native-grid humanoid parts (back-to-front order)."""
    parts = []
    # legs
    for side, x0 in (("left", cx - 9), ("right", cx + 3)):
        lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)
        d.rectangle([x0, 56, x0 + 6, 86], fill=C(pants))
        d.rectangle([x0 - 1, 84, x0 + 7, 89], fill=C((30, 26, 24)))
        parts.append(part(f"leg_{side}", lay, cidx, cid))
    # back arm (viewer-left) behind torso for bent pose variants drawn later;
    # straight-down arms are listed before torso too (sleeve caps come from torso)
    def arm(side, sgn, pose):
        lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)
        sx = cx + sgn * 13
        if pose == "down":
            pts = [(sx, 34), (sx + sgn * 2, 48), (sx + sgn * 2, 62)]
            tube_px(d, pts, 6, C(skin))
            tube_px(d, [(sx, 34), lerp2((sx, 34), pts[1], 0.45)], 8, C(cloth))
        elif pose == "extended":
            sy = 36
            tube_px(d, [(sx, sy), (sx + sgn * 20, sy)], 6, C(skin))
            tube_px(d, [(sx, sy), (sx + sgn * 7, sy)], 8, C(cloth))
            d.ellipse([sx + sgn * 20 - 3, sy - 3, sx + sgn * 20 + 3, sy + 3],
                      fill=C(skin))
        elif pose == "hip":  # hand on hip
            pts = [(sx, 34), (sx + sgn * 8, 46), (cx + sgn * 5, 54)]
            tube_px(d, pts, 6, C(skin))
            tube_px(d, [pts[0], lerp2(pts[0], pts[1], 0.45)], 8, C(cloth))
        elif pose == "raised_bent":
            pts = [(sx, 34), (sx + sgn * 9, 24), (sx + sgn * 3, 12)]
            tube_px(d, pts, 6, C(skin))
            tube_px(d, [pts[0], lerp2(pts[0], pts[1], 0.45)], 8, C(cloth))
        return part(f"arm_{side}", lay, cidx, cid)
    deferred_arms = []
    for rec, pose_name in ((arm("left", -1, arm_left), arm_left),
                           (arm("right", 1, arm_right), arm_right)):
        if pose_name == "hip":
            deferred_arms.append(rec)  # hand-on-hip arm sits in front of torso
        else:
            parts.append(rec)
    # torso (+shoulder caps)
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)
    d.rectangle([cx - 9, 30, cx + 9, 58], fill=C(cloth))
    d.ellipse([cx - 13, 28, cx - 5, 37], fill=C(cloth))
    d.ellipse([cx + 5, 28, cx + 13, 37], fill=C(cloth))
    d.rectangle([cx - 9, 54, cx + 9, 58], fill=C((34, 30, 40)))
    parts.append(part("upper_clothing", lay, cidx, cid))
    parts.extend(deferred_arms)
    # head
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)
    d.ellipse([cx - 8, 11, cx + 8, 28], fill=C(skin))
    d.ellipse([cx - 5, 18, cx - 3, 20], fill=C((24, 20, 20)))
    d.ellipse([cx + 3, 18, cx + 5, 20], fill=C((24, 20, 20)))
    d.line([cx - 2, 24, cx + 2, 24], fill=C((120, 70, 60)), width=1)
    parts.append(part("head", lay, cidx, cid))
    # hair
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)
    if hair_style == "cap":
        d.ellipse([cx - 10, 5, cx + 10, 16], fill=C(hair_c))
        d.rectangle([cx - 10, 12, cx - 6, 24], fill=C(hair_c))
        d.rectangle([cx + 6, 12, cx + 10, 24], fill=C(hair_c))
    elif hair_style == "bun":
        d.ellipse([cx - 10, 6, cx + 10, 16], fill=C(hair_c))
        d.ellipse([cx - 4, 1, cx + 4, 9], fill=C(hair_c))
    elif hair_style == "big":
        d.ellipse([cx - 19, 0, cx + 19, 30], fill=C(hair_c))
        d.rectangle([cx - 19, 18, cx - 11, 50], fill=C(hair_c))
        d.rectangle([cx + 11, 18, cx + 19, 52], fill=C(hair_c))
        d.ellipse([cx - 19, 46, cx - 9, 56], fill=C(hair_c))
        d.ellipse([cx + 10, 48, cx + 20, 58], fill=C(hair_c))
        # face opening: erase hair where the face is so head shows through
        d.ellipse([cx - 8, 9, cx + 8, 27], fill=(0, 0, 0, 0))
    parts.append(part("hair", lay, cidx, cid))
    return parts


def build_pixel():
    entries = []
    # P1 plain humanoid sprite
    parts = pixel_humanoid("charA", 0, skin=(240, 196, 160), cloth=(28, 150, 150),
                           pants=(44, 54, 120), hair_c=(96, 54, 26))
    bg = pixel_bg(SEED + 1)
    beauty, res = assemble(parts, bg, scale=8)
    entries.append(write_entry(
        "P1", "pixel_art", beauty, bg, parts, res, "easy", [],
        "Humanoid sprite, arms down. Native 64x96 grid upscaled NEAREST x8.",
        "layer_alpha_exact", scale_for_clean=8))
    # P2 creature: three arms, tail, horn, ear (unusual anatomy)
    parts = []
    body_c, body_l = (128, 84, 190), (168, 118, 220)
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # tail (behind body)
    tube_px(d, [(40, 58), (52, 64), (58, 56), (57, 45)], 5, C((150, 80, 170)))
    d.ellipse([52, 39, 62, 50], fill=C((230, 90, 170)))
    parts.append(part("tail", lay))
    for side, x0 in (("left", 24), ("right", 36)):
        lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)
        d.rectangle([x0, 66, x0 + 6, 88], fill=C((90, 58, 140)))
        d.rectangle([x0 - 1, 86, x0 + 7, 90], fill=C((40, 28, 56)))
        parts.append(part(f"leg_{side}", lay))
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # arm_left
    tube_px(d, [(23, 47), (11, 57)], 5, C(body_l)); d.ellipse([7, 54, 13, 60], fill=C(body_l))
    parts.append(part("arm_left", lay))
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # arm_middle (raised)
    tube_px(d, [(43, 44), (55, 30)], 5, C(body_l)); d.ellipse([53, 24, 60, 31], fill=C(body_l))
    parts.append(part("arm_middle", lay))
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # arm_right
    tube_px(d, [(43, 48), (54, 55)], 5, C(body_l)); d.ellipse([51, 52, 58, 59], fill=C(body_l))
    parts.append(part("arm_right", lay))
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # body
    d.ellipse([20, 40, 45, 72], fill=C(body_c))
    parts.append(part("body", lay))
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # head + snout
    d.ellipse([21, 21, 43, 41], fill=C(body_l))
    d.ellipse([17, 31, 33, 42], fill=C((190, 150, 225)))
    d.ellipse([26, 28, 28, 30], fill=C((20, 16, 28)))
    d.ellipse([35, 28, 37, 30], fill=C((20, 16, 28)))
    parts.append(part("head", lay))
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # ear
    d.polygon([(41, 24), (50, 19), (44, 33)], fill=C(body_c))
    parts.append(part("ear", lay, part_id="ear_1"))
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # horn
    d.polygon([(28, 23), (34, 7), (39, 23)], fill=C((240, 226, 170)))
    parts.append(part("horn", lay, part_id="horn_1"))
    bg = pixel_bg(SEED + 2, sky=(150, 196, 220), ground=(96, 150, 84))
    beauty, res = assemble(parts, bg, scale=8)
    entries.append(write_entry(
        "P2", "pixel_art", beauty, bg, parts, res, "medium",
        ["three_arms", "tail", "horn"],
        "Creature sprite with three arms, tail and horn (unusual anatomy). "
        "Native 64x96 upscaled NEAREST x8.", "layer_alpha_exact",
        scale_for_clean=8))
    # P3 big hair + sword prop occluding torso/arm
    parts = pixel_humanoid("charA", 0, skin=(246, 206, 170), cloth=(200, 70, 90),
                           pants=(52, 44, 92), hair_c=(150, 70, 160),
                           hair_style="big", arm_right="hip")
    # both arms in front of the hair locks; sword prop in front of right arm
    for lbl in ("arm_left", "arm_right"):
        rec = next(p for p in parts if p["label"] == lbl)
        parts.remove(rec)
        parts.append(rec)
    lay = new_layer((PW, PH)); d = ImageDraw.Draw(lay)  # sword prop (front)
    d.polygon([(30, 72), (33, 69), (58, 20), (61, 23)], fill=C((205, 214, 224)))
    d.polygon([(27, 66), (37, 72), (34, 76), (25, 70)], fill=C((230, 180, 60)))
    d.line([24, 76, 29, 82], fill=C((90, 58, 30)), width=3)
    parts.append(part("prop", lay))
    bg = pixel_bg(SEED + 3, sky=(52, 44, 84), ground=(44, 48, 70))
    beauty, res = assemble(parts, bg, scale=8)
    entries.append(write_entry(
        "P3", "pixel_art", beauty, bg, parts, res, "hard", ["oversized_hair"],
        "Humanoid with oversized hair; sword prop drawn in front occludes "
        "torso and right arm. Native 64x96 upscaled NEAREST x8.",
        "layer_alpha_exact", scale_for_clean=8))
    # P4 extended horizontal arm (structural variant) + bun
    parts = pixel_humanoid("charA", 0, skin=(224, 172, 124), cloth=(70, 120, 220),
                           pants=(36, 40, 48), hair_c=(40, 28, 20),
                           hair_style="bun", arm_right="extended", arm_left="hip")
    bg = pixel_bg(SEED + 4, sky=(120, 170, 205), ground=(110, 130, 80))
    beauty, res = assemble(parts, bg, scale=8)
    entries.append(write_entry(
        "P4", "pixel_art", beauty, bg, parts, res, "medium", [],
        "Humanoid sprite with right arm extended horizontally (structural "
        "lane pose), left hand on hip, hair bun. Native 64x96 NEAREST x8.",
        "layer_alpha_exact", scale_for_clean=8))
    return entries


# ---------------------------------------------------------------- flat vector
FW, FH = 640, 960


def flat_bg(seed, top=(214, 226, 238), bottom=(246, 240, 222), ground=(168, 196, 150)):
    grad = np.zeros((FH, FW, 3), dtype=np.uint8)
    t = np.linspace(0, 1, FH)[:, None, None]
    grad[:] = (np.array(top) * (1 - t) + np.array(bottom) * t).astype(np.uint8)
    img = Image.fromarray(grad, "RGB")
    d = ImageDraw.Draw(img)
    d.ellipse([-160, 800, 420, 1060], fill=ground)
    d.ellipse([330, 830, 760, 1040], fill=ground)
    rng = random.Random(seed)
    for _ in range(14):
        x, y = rng.randrange(FW), rng.randrange(820, 940)
        d.ellipse([x, y, x + 14, y + 6], fill=(140, 176, 124))
    return img


def flat_humanoid(cid, cidx, *, skin, cloth, pants, hair_c, cx=320, s=1.0,
                  pose="stand", with_hat=False, hair_style="cap"):
    """Flat humanoid on 640x960. Returns back-to-front part list."""
    def P(x, y):
        return (cx + (x - 320) * s, y * s if s != 1.0 else y)

    def limb(d, pts, w, color):
        tube_px(d, [P(x, y) for x, y in pts], int(w * s), C(color))

    parts = []
    # legs
    for side, sgn in (("left", -1), ("right", 1)):
        lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
        hip = (320 + sgn * 32, 590); knee = (320 + sgn * 38, 765)
        ank = (320 + sgn * 40, 895)
        if pose == "walk" and side == "left":
            knee, ank = (320 - 52, 760), (320 - 84, 888)
        if pose == "walk" and side == "right":
            knee, ank = (320 + 52, 772), (320 + 88, 880)
        limb(d, [hip, knee, ank], 50, pants)
        ax, ay = P(*ank)
        d.ellipse([ax - 34 * s, ay - 4, ax + 30 * s, ay + 30 * s], fill=C((38, 32, 30)))
        parts.append(part(f"leg_{side}", lay, cidx, cid))
    # arms (behind torso unless pose says front)
    arm_poses = {
        "down":   {1: [(372, 360), (408, 525), (414, 655)],
                   -1: [(268, 360), (232, 525), (226, 655)]},
        "extend_right": {1: [(372, 360), (500, 362), (618, 364)],
                         -1: [(268, 360), (232, 525), (226, 655)]},
        "hip_left": {1: [(372, 360), (408, 525), (414, 655)],
                     -1: [(268, 360), (224, 505), (292, 565)]},
        "behind": {1: [(372, 360), (430, 500), (352, 565)],
                   -1: [(268, 360), (248, 505), (288, 640)]},
        "walk":   {1: [(372, 360), (420, 480), (398, 610)],
                   -1: [(268, 360), (222, 490), (246, 620)]},
    }
    ap = arm_poses[pose if pose in arm_poses else "down"]
    front_arm = pose == "behind"  # right arm in front of torso
    deferred = []
    for side, sgn in (("left", -1), ("right", 1)):
        lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
        pts = ap[sgn]
        limb(d, pts, 42, skin)
        limb(d, [pts[0], lerp2(pts[0], pts[1], 0.42)], 52, cloth)  # sleeve
        rec = part(f"arm_{side}", lay, cidx, cid)
        if front_arm and side == "right":
            deferred.append(rec)
        else:
            parts.append(rec)
    # backpack (behind torso, peeks on viewer-right) when requested via pose attr
    if getattr(flat_humanoid, "_pending_backpack", None) == cid:
        lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
        x0, y0 = P(cx + 28 * s, 345); x1, y1 = P(cx + 150 * s, 605)
        d.rounded_rectangle([x0, y0, x1, y1], radius=int(26 * s), fill=C((232, 150, 44)))
        px0, py0 = P(cx + 72 * s, 460); px1, py1 = P(cx + 132 * s, 580)
        d.rounded_rectangle([px0, py0, px1, py1], radius=int(18 * s), fill=C((196, 110, 32)))
        parts.append(part("backpack", lay, cidx, cid, part_id="backpack"))
        flat_humanoid._pending_backpack = None
    # torso (+shoulder caps)
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
    torso_poly = [P(258, 330), P(382, 330), P(392, 612), P(248, 612)]
    d.polygon(torso_poly, fill=C(cloth))
    for sx in (252, 372):
        x, y = P(sx, 345)
        d.ellipse([x - 26 * s, y - 26 * s, x + 26 * s, y + 26 * s], fill=C(cloth))
    parts.append(part("upper_clothing", lay, cidx, cid))
    parts.extend(deferred)
    # head
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
    hx0, hy0 = P(cx - 50 * s, 148); hx1, hy1 = P(cx + 50 * s, 302)
    d.ellipse([hx0, hy0, hx1, hy1], fill=C(skin))
    for ex in (-20, 14):
        x, y = P(cx + ex * s, 222)
        d.ellipse([x, y, x + 13 * s, y + 17 * s], fill=C((26, 20, 20)))
    mx0, my = P(cx - 14 * s, 262)
    d.line([mx0, my, mx0 + 28 * s, my], fill=C((150, 84, 66)), width=max(2, int(5 * s)))
    parts.append(part("head", lay, cidx, cid))
    # hair
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
    x0, y0 = P(cx - 62 * s, 112); x1, y1 = P(cx + 62 * s, 238)
    d.ellipse([x0, y0, x1, y1], fill=C(hair_c))
    if hair_style == "long":
        for bx in (cx - 62, cx + 38):
            bx0, by0 = P(bx * 1.0 if False else bx, 210)
            d.rectangle([bx0, by0, bx0 + 24 * s, by0 + 130 * s], fill=C(hair_c))
    elif hair_style == "bun":
        bx, by = P(cx + 44 * s, 104)
        d.ellipse([bx - 24 * s, by - 24 * s, bx + 24 * s, by + 24 * s], fill=C(hair_c))
    # face opening: erase hair over the face so eyes/mouth stay visible
    ex0, ey0 = P(cx - 42 * s, 182); ex1, ey1 = P(cx + 42 * s, 296)
    d.ellipse([ex0, ey0, ex1, ey1], fill=(0, 0, 0, 0))
    parts.append(part("hair", lay, cidx, cid))
    if with_hat:
        lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
        bx0, by0 = P(cx - 86 * s, 126); bx1, by1 = P(cx + 86 * s, 172)
        d.ellipse([bx0, by0, bx1, by1], fill=C((214, 48, 64)))
        tx0, ty0 = P(cx - 44 * s, 42); tx1, ty1 = P(cx + 44 * s, 140)
        d.rectangle([tx0, ty0, tx1, ty1], fill=C((180, 34, 52)))
        d.rectangle([tx0, ty1 - 22 * s, tx1, ty1], fill=C((120, 22, 38)))
        parts.append(part("hat", lay, cidx, cid, part_id="hat"))
    return parts


def build_flat():
    entries = []
    # F1 plain flat humanoid with hat
    parts = flat_humanoid("charA", 0, skin=(248, 205, 165), cloth=(20, 168, 158),
                          pants=(40, 52, 116), hair_c=(104, 60, 30), with_hat=True)
    bg = flat_bg(SEED + 11)
    beauty, res = assemble(parts, bg)
    entries.append(write_entry(
        "F1", "illustration_flat", beauty, bg, parts, res, "easy", [],
        "Flat vector humanoid, arms down, hat accessory (topmost layer).",
        "layer_alpha_exact"))
    # F2 occluded: left arm + backpack behind torso, right arm on hip in front.
    # Backpack peeks right of torso; left forearm/hand partly covered by torso.
    flat_humanoid._pending_backpack = "charA"
    parts = flat_humanoid("charA", 0, skin=(238, 190, 140), cloth=(222, 96, 64),
                          pants=(52, 58, 74), hair_c=(58, 36, 22), cx=300,
                          pose="behind", hair_style="long")
    bg = flat_bg(SEED + 12, top=(232, 214, 196))
    beauty, res = assemble(parts, bg)
    entries.append(write_entry(
        "F2", "illustration_flat", beauty, bg, parts, res, "hard", [],
        "Flat humanoid occluded: left arm passes behind torso (hand reappears "
        "below torso hem), backpack behind torso peeking on viewer-right. "
        "Right arm bent in front of torso.",
        "layer_alpha_exact"))
    # F3 two overlapping flat characters; charA extended arm behind charB torso
    parts_a = flat_humanoid("charA", 0, skin=(248, 205, 165), cloth=(20, 168, 158),
                            pants=(40, 52, 116), hair_c=(104, 60, 30), cx=238,
                            pose="extend_right")
    parts_b = flat_humanoid("charB", 1, skin=(214, 160, 116), cloth=(238, 132, 36),
                            pants=(96, 52, 120), hair_c=(30, 26, 34), cx=356,
                            with_hat=True)
    parts = parts_a + parts_b
    bg = flat_bg(SEED + 13, top=(205, 228, 210))
    beauty, res = assemble(parts, bg)
    entries.append(write_entry(
        "F3", "illustration_flat", beauty, bg, parts, res, "hard", [],
        "Two overlapping flat characters: charB (front, hat) occludes charA "
        "torso/legs and the middle of charA's horizontally extended arm.",
        "layer_alpha_exact"))
    # F4 flat creature: body, head, horns x2, ears x2, wings x2, tail, legs x4
    parts = []
    body_c, body_d, accent = (116, 102, 172), (88, 76, 142), (232, 176, 64)
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)  # far wing (behind body)
    d.polygon([(340, 380), (470, 170), (562, 232), (430, 420)], fill=C(body_d))
    d.polygon([(356, 372), (452, 226), (500, 262), (414, 392)], fill=C(body_c))
    parts.append(part("wing", lay, part_id="wing_far"))
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)  # tail
    tube_px(d, [(452, 470), (548, 548), (572, 680)], 44, C(body_d))
    d.polygon([(548, 660), (612, 700), (552, 724)], fill=C(accent))
    parts.append(part("tail", lay))
    leg_defs = [("leg_front_left", (228, 560), (214, 730), (206, 892), True),
                ("leg_back_left", (292, 575), (286, 740), (284, 892), True),
                ("leg_front_right", (392, 575), (398, 740), (400, 892), True),
                ("leg_back_right", (448, 555), (468, 725), (478, 892), True)]
    tail_legs = []
    for label, hip, knee, ank, front in leg_defs:
        lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
        tube_px(d, [hip, knee, ank], 54, C(body_d if not front else body_c))
        d.ellipse([ank[0] - 30, ank[1] - 6, ank[0] + 28, ank[1] + 26], fill=C((52, 44, 52)))
        tail_legs.append(part(label, lay, part_id=label))
    parts.append(tail_legs[1]); parts.append(tail_legs[3])  # far legs behind body
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)  # body
    d.ellipse([178, 356, 478, 598], fill=C(body_c))
    d.ellipse([222, 500, 438, 610], fill=C((150, 134, 204)))
    parts.append(part("body", lay))
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)  # near wing folded on flank
    d.polygon([(238, 428), (364, 468), (332, 584), (218, 562)], fill=C(body_c))
    d.polygon([(252, 448), (340, 482), (322, 556), (244, 540)], fill=C((146, 130, 198)))
    parts.append(part("wing", lay, part_id="wing_near"))
    parts.append(tail_legs[0]); parts.append(tail_legs[2])  # near legs in front
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)  # head + snout
    d.ellipse([118, 258, 308, 442], fill=C((140, 124, 196)))
    d.ellipse([96, 352, 228, 452], fill=C((172, 156, 220)))
    d.ellipse([176, 318, 194, 340], fill=C((26, 20, 30)))
    d.ellipse([124, 396, 144, 414], fill=C((70, 52, 84)))
    parts.append(part("head", lay))
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)  # ear far
    d.polygon([(272, 286), (330, 238), (322, 330)], fill=C(body_d))
    parts.append(part("ear", lay, part_id="ear_far"))
    lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)  # ear near
    d.polygon([(150, 292), (104, 232), (164, 300)], fill=C(body_c))
    parts.append(part("ear", lay, part_id="ear_near"))
    for i, poly in enumerate(([(186, 272), (168, 178), (222, 256)],
                              [(252, 268), (262, 170), (292, 262)]), start=1):
        lay = new_layer((FW, FH)); d = ImageDraw.Draw(lay)
        d.polygon(poly, fill=C(accent))
        parts.append(part("horn", lay, part_id=f"horn_{i}"))
    bg = flat_bg(SEED + 14, top=(196, 220, 238))
    beauty, res = assemble(parts, bg)
    entries.append(write_entry(
        "F4", "illustration_flat", beauty, bg, parts, res, "medium",
        ["wings", "tail", "horns"],
        "Flat creature: wings behind body, far legs behind body, horns and "
        "ears on head, curled tail with tuft.",
        "layer_alpha_exact"))
    return entries


# ---------------------------------------------------------------- Blender
BLENDER_SRC = r'''
import bpy, json, math, os, sys
from mathutils import Vector

OUT = sys.argv[sys.argv.index("--") + 1]
RES_X, RES_Y = 512, 768

_vals = [0.0, 0.5, 1.0]
_cols = [(r, g, b) for r in _vals for g in _vals for b in _vals
         if (r, g, b) != (0.0, 0.0, 0.0)]
_cols.sort(key=lambda c: (int(c[0] * 255) * 73856093) ^ (int(c[1] * 255) * 19349663)
                         ^ (int(c[2] * 255) * 83492791))
PALETTE = _cols[:26]


def mat_p(name, rgb, rough=0.85):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    return m


def mat_e(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out.inputs[0])
    return m


def activate(o):
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o


def apply_scale(o):
    activate(o)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)


def apply_mods(o):
    activate(o)
    for md in list(o.modifiers):
        bpy.ops.object.modifier_apply(modifier=md.name)


def box(name, loc, dims, mat, rot=(0, 0, 0), bevel=0.04):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.dimensions = dims
    apply_scale(o)
    if bevel > 0:
        mod = o.modifiers.new("bev", "BEVEL")
        mod.width = min(bevel, min(dims) * 0.45)
        mod.segments = 2
    if mat:
        o.data.materials.append(mat)
    return o


def sphere(name, loc, scale, mat, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=14, radius=1.0,
                                         location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    apply_scale(o)
    for p in o.data.polygons:
        p.use_smooth = True
    if mat:
        o.data.materials.append(mat)
    return o


def ball(name, loc, r, mat):
    return sphere(name, loc, (r, r, r), mat)


def cyl(name, loc, radius, depth, mat, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=radius, depth=depth,
                                        location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    if mat:
        o.data.materials.append(mat)
    return o


def cone(name, loc, r1, r2, depth, mat, rot=(0, 0, 0), scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=r1, radius2=r2,
                                    depth=depth, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    if scale != (1, 1, 1):
        apply_scale(o)
    if mat:
        o.data.materials.append(mat)
    return o


def tube(name, p1, p2, r, mat):
    a, b = Vector(p1), Vector(p2)
    d = b - a
    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=r, depth=d.length,
                                        location=(a + b) / 2)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    if mat:
        o.data.materials.append(mat)
    return o


def join(name, objs):
    if len(objs) == 1:
        objs[0].name = name
        return objs[0]
    for o in objs:
        apply_mods(o)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = bpy.context.active_object
    o.name = name
    return o


def human_cols(skin, hair, cloth, pants, accent=(0.85, 0.20, 0.27)):
    return {
        "skin": (skin, 0.65), "hair": (hair, 0.9),
        "upper_clothing": (cloth, 0.85), "pants": (pants, 0.9),
        "shoe": ((0.16, 0.13, 0.12), 0.7), "dark": ((0.08, 0.07, 0.07), 0.5),
        "hat": (accent, 0.7),
        "hat_dark": ((accent[0] * 0.6, accent[1] * 0.6, accent[2] * 0.6), 0.7),
        "backpack": ((0.85, 0.45, 0.12), 0.85),
        "backpack_dark": ((0.62, 0.30, 0.08), 0.85),
        "prop": ((0.80, 0.55, 0.28), 0.9),
        "prop_dark": ((0.55, 0.38, 0.18), 0.9),
        "wing": ((0.45, 0.40, 0.75), 0.8), "wing_dark": ((0.32, 0.28, 0.60), 0.8),
        "tail": ((0.40, 0.35, 0.70), 0.85), "tail_tuft": ((0.92, 0.65, 0.20), 0.85),
    }


def default_pose():
    return {
        "leg_left": ((-0.23, 0, 1.48), (-0.25, 0, 0.76), (-0.26, 0, 0.16)),
        "leg_right": ((0.23, 0, 1.48), (0.25, 0, 0.76), (0.26, 0, 0.16)),
        "arm_left": ((-0.58, 0, 2.56), (-0.73, -0.03, 1.98), (-0.76, -0.06, 1.46)),
        "arm_right": ((0.58, 0, 2.56), (0.73, -0.03, 1.98), (0.76, -0.06, 1.46)),
        "hair": "cap",
    }


def build_humanoid(cid, cidx, origin, cols, pose):
    ox, oy = origin

    def P(p):
        return (p[0] + ox, p[1] + oy, p[2])

    M = {k: mat_p(cid + "_" + k, v[0], v[1]) for k, v in cols.items()}
    parts = []

    def add(obj, label, part_id=None, occ=(), amodal=False):
        parts.append({"key": cid + "_" + (part_id or label), "label": label,
                      "part_id": part_id or label, "character_index": cidx,
                      "character_id": cid, "obj": obj,
                      "occluded_by": list(occ), "amodal": amodal})
        return obj

    for side in ("left", "right"):
        H, K, A = [P(p) for p in pose["leg_" + side]]
        objs = [tube(cid + "_" + side + "_thigh", H, K, 0.135, M["pants"]),
                tube(cid + "_" + side + "_shin", K, A, 0.115, M["pants"]),
                ball(cid + "_" + side + "_knee", K, 0.12, M["pants"]),
                box(cid + "_" + side + "_foot", (A[0], A[1] - 0.09, 0.075),
                    (0.20, 0.44, 0.15), M["shoe"], bevel=0.05)]
        add(join(cid + "_leg_" + side, objs), "leg_" + side)
    for side in ("left", "right"):
        S, E, W = [P(p) for p in pose["arm_" + side]]
        sleeve_end = tuple(S[i] + (E[i] - S[i]) * 0.38 for i in range(3))
        objs = [tube(cid + "_" + side + "_sleeve", S, sleeve_end, 0.14,
                     M["upper_clothing"]),
                tube(cid + "_" + side + "_up", S, E, 0.105, M["skin"]),
                ball(cid + "_" + side + "_elb", E, 0.105, M["skin"]),
                tube(cid + "_" + side + "_fore", E, W, 0.095, M["skin"]),
                ball(cid + "_" + side + "_hand", W, 0.115, M["skin"])]
        add(join(cid + "_arm_" + side, objs), "arm_" + side)
    objs = [box(cid + "_torso", (ox, oy, 2.08), (0.94, 0.50, 1.32),
                M["upper_clothing"], bevel=0.07),
            ball(cid + "_cap_l", P((-0.55, 0, 2.56)), 0.20, M["upper_clothing"]),
            ball(cid + "_cap_r", P((0.55, 0, 2.56)), 0.20, M["upper_clothing"])]
    add(join(cid + "_upper_clothing", objs), "upper_clothing")
    objs = [sphere(cid + "_head", (ox, oy, 3.02), (0.40, 0.38, 0.47), M["skin"]),
            ball(cid + "_eye_l", P((-0.15, -0.34, 3.06)), 0.05, M["dark"]),
            ball(cid + "_eye_r", P((0.15, -0.34, 3.06)), 0.05, M["dark"])]
    add(join(cid + "_head", objs), "head")
    objs = [sphere(cid + "_haircap", (ox, oy + 0.10, 3.20), (0.47, 0.43, 0.40),
                   M["hair"])]
    if pose.get("hair") == "bun":
        objs.append(ball(cid + "_bun", (ox, oy + 0.30, 3.50), 0.17, M["hair"]))
    if pose.get("hair") == "long":
        objs.append(box(cid + "_hairback", (ox, oy + 0.32, 2.72),
                        (0.80, 0.30, 1.15), M["hair"], bevel=0.08))
    add(join(cid + "_hair", objs), "hair")
    return parts, {"P": P, "M": M, "ox": ox, "oy": oy, "add": add, "cid": cid}


def add_hat(ctx):
    ox, oy, M, add, cid = ctx["ox"], ctx["oy"], ctx["M"], ctx["add"], ctx["cid"]
    rot = (0.10, 0, 0.06)
    objs = [cyl(cid + "_hatbrim", (ox, oy, 3.40), 0.57, 0.07, M["hat"], rot=rot),
            cyl(cid + "_hattop", (ox, oy - 0.02, 3.55), 0.33, 0.34, M["hat"], rot=rot),
            cyl(cid + "_hatband", (ox, oy - 0.01, 3.43), 0.345, 0.10,
                M["hat_dark"], rot=rot)]
    add(join(cid + "_hat", objs), "hat", part_id="hat")


def add_backpack(ctx):
    ox, oy, M, add, cid = ctx["ox"], ctx["oy"], ctx["M"], ctx["add"], ctx["cid"]
    objs = [box(cid + "_bp", (ox + 0.24, oy + 0.44, 2.12), (1.0, 0.36, 1.0),
                M["backpack"], bevel=0.08),
            box(cid + "_bppocket", (ox + 0.24, oy + 0.68, 1.92), (0.66, 0.20, 0.55),
                M["backpack_dark"], bevel=0.06),
            cyl(cid + "_bproll", (ox + 0.24, oy + 0.44, 2.68), 0.13, 0.76,
                M["backpack_dark"], rot=(0, math.radians(90), 0))]
    add(join(cid + "_backpack", objs), "backpack", part_id="backpack")


def add_prop(ctx):
    ox, oy, M, add, cid = ctx["ox"], ctx["oy"], ctx["M"], ctx["add"], ctx["cid"]
    objs = [box(cid + "_propbox", (ox, oy - 0.62, 1.95), (1.15, 0.55, 0.85),
                M["prop"], bevel=0.03),
            box(cid + "_proptape", (ox, oy - 0.62, 2.39), (1.17, 0.57, 0.06),
                M["prop_dark"], bevel=0.02)]
    add(join(cid + "_prop", objs), "prop", part_id="prop")


def add_wing(ctx, side):
    ox, oy, M, P, add, cid = (ctx["ox"], ctx["oy"], ctx["M"], ctx["P"],
                              ctx["add"], ctx["cid"])
    sgn = 1 if side == "right" else -1
    objs = [cone(cid + "_wing_" + side + "_a", P((sgn * 0.42, 0.30, 2.75)),
                 0.55, 0.06, 1.55, M["wing"], rot=(0.45, -sgn * 0.65, 0),
                 scale=(1.5, 0.35, 1.0)),
            cone(cid + "_wing_" + side + "_b", P((sgn * 0.62, 0.38, 2.45)),
                 0.42, 0.05, 1.15, M["wing_dark"], rot=(0.55, -sgn * 0.9, 0),
                 scale=(1.5, 0.35, 1.0))]
    add(join(cid + "_wing_" + side, objs), "wing", part_id="wing_" + side, amodal=True)


def add_tail(ctx, pts_local, r=0.09):
    M, P, add, cid = ctx["M"], ctx["P"], ctx["add"], ctx["cid"]
    pts = [P(p) for p in pts_local]
    objs = []
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        objs.append(tube(cid + "_tail_" + str(i), a, b, r, M["tail"]))
        objs.append(ball(cid + "_tailj_" + str(i), b, r, M["tail"]))
    last = pts[-1]
    objs.append(sphere(cid + "_tuft", last, (r * 1.7, r * 1.7, r * 2.4),
                       M["tail_tuft"]))
    add(join(cid + "_tail", objs), "tail", part_id="tail")


def add_ear(ctx, side):
    M, P, add, cid = ctx["M"], ctx["P"], ctx["add"], ctx["cid"]
    sgn = 1 if side == "right" else -1
    e = cone(cid + "_ear_" + side, P((sgn * 0.42, 0, 3.24)), 0.12, 0.02, 0.42,
             M["skin"], rot=(0, -sgn * 1.05, 0), scale=(1, 0.55, 1))
    add(e, "ear", part_id="ear_" + side)


def find(parts, key):
    for p in parts:
        if p["key"] == key:
            return p
    raise KeyError(key)


def cam_pos(target, az_deg, dist, height):
    az = math.radians(az_deg)
    return (target[0] + math.sin(az) * dist, target[1] - math.cos(az) * dist,
            target[2] + height)


def build_B1():
    pose = default_pose()
    parts, ctx = build_humanoid("charA", 0, (0, 0),
        human_cols((0.93, 0.68, 0.52), (0.30, 0.16, 0.06), (0.08, 0.55, 0.58),
                   (0.18, 0.22, 0.48)), pose)
    add_hat(ctx)
    return "B1", parts, (0, 0, 1.85), cam_pos((0, 0, 1.85), 14, 6.3, 0.9)


def build_B2():
    pose = default_pose()
    pose["leg_left"] = ((-0.23, 0, 1.48), (-0.30, -0.34, 0.80), (-0.32, -0.58, 0.16))
    pose["leg_right"] = ((0.23, 0, 1.48), (0.28, 0.30, 0.82), (0.30, 0.50, 0.16))
    pose["arm_right"] = ((0.58, 0, 2.56), (1.00, -0.06, 3.02), (0.82, -0.30, 3.44))
    pose["arm_left"] = ((-0.58, 0, 2.56), (-0.72, 0.18, 2.00), (-0.74, 0.36, 1.52))
    pose["hair"] = "long"
    parts, ctx = build_humanoid("charA", 0, (0, 0),
        human_cols((0.88, 0.62, 0.46), (0.16, 0.10, 0.08), (0.72, 0.25, 0.30),
                   (0.30, 0.32, 0.38)), pose)
    return "B2", parts, (0, 0, 1.78), cam_pos((0, 0, 1.78), 16, 6.5, 0.9)


def build_B3():
    pose = default_pose()
    pose["arm_left"] = ((-0.58, 0, 2.56), (-0.80, -0.16, 2.02), (-0.38, -0.30, 1.42))
    pose["arm_right"] = ((0.58, 0, 2.56), (0.82, -0.28, 2.04), (0.50, -0.58, 1.60))
    pose["hair"] = "bun"
    parts, ctx = build_humanoid("charA", 0, (0, 0),
        human_cols((0.95, 0.72, 0.56), (0.55, 0.30, 0.10), (0.25, 0.40, 0.75),
                   (0.42, 0.30, 0.20)), pose)
    add_prop(ctx)
    for key in ("charA_arm_left", "charA_arm_right", "charA_upper_clothing"):
        p = find(parts, key)
        p["occluded_by"] = ["prop"]
        p["amodal"] = True
    return "B3", parts, (0, 0, 1.85), cam_pos((0, 0, 1.85), 15, 6.1, 0.9)


def build_B4():
    th = math.radians(38)
    ca, sa = math.cos(th), math.sin(th)

    def T(p):
        x, y, z = p
        return (x * ca - y * sa, x * sa + y * ca, z)

    M = {"body": mat_p("cr_body", (0.42, 0.36, 0.66), 0.85),
         "belly": mat_p("cr_belly", (0.62, 0.55, 0.82), 0.85),
         "muzzle": mat_p("cr_muzzle", (0.74, 0.66, 0.88), 0.85),
         "horn": mat_p("cr_horn", (0.92, 0.72, 0.28), 0.6),
         "wing": mat_p("cr_wing", (0.30, 0.28, 0.58), 0.8),
         "wing2": mat_p("cr_wing2", (0.48, 0.42, 0.78), 0.8),
         "ear": mat_p("cr_ear", (0.78, 0.62, 0.84), 0.85),
         "dark": mat_p("cr_dark", (0.10, 0.08, 0.10), 0.6),
         "leg": mat_p("cr_leg", (0.36, 0.30, 0.58), 0.85)}
    parts = []

    def add(obj, label, part_id, occ=(), amodal=False):
        parts.append({"key": "charA_" + part_id, "label": label,
                      "part_id": part_id, "character_index": 0,
                      "character_id": "charA", "obj": obj,
                      "occluded_by": list(occ), "amodal": amodal})
        return obj

    # wings (behind body)
    wfar = cone("cr_wing_far", T((-0.15, 0.44, 2.42)), 0.82, 0.06, 1.75,
                M["wing"], rot=(-0.55, 0.35, th), scale=(1.45, 0.30, 1.0))
    add(wfar, "wing", "wing_far", occ=("body",), amodal=True)
    wnear = cone("cr_wing_near", T((-0.15, -0.44, 2.42)), 0.82, 0.06, 1.75,
                 M["wing2"], rot=(0.55, 0.35, th), scale=(1.45, 0.30, 1.0))
    add(wnear, "wing", "wing_near")
    # tail
    tpts = [T(p) for p in [(1.32, 0, 1.82), (1.82, 0.10, 2.12), (2.12, 0.22, 2.52)]]
    tobjs = []
    for i, (a, b) in enumerate(zip(tpts, tpts[1:])):
        tobjs.append(tube("cr_tail_" + str(i), a, b, 0.13, M["leg"]))
        tobjs.append(ball("cr_tailj_" + str(i), b, 0.13, M["leg"]))
    tobjs.append(sphere("cr_tuft", tpts[-1], (0.24, 0.20, 0.38), M["horn"],
                        rot=(0, 0, th)))
    add(join("charA_tail", tobjs), "tail", "tail")
    # legs
    leg_specs = [("leg_front_left", -0.92, 0.32, True),
                 ("leg_front_right", -0.92, -0.32, False),
                 ("leg_back_left", 0.92, 0.32, True),
                 ("leg_back_right", 0.92, -0.32, False)]
    for label, hx, hy, far in leg_specs:
        hip, knee, ank = T((hx, hy, 1.30)), T((hx * 1.02, hy * 1.08, 0.68)), T((hx, hy, 0.16))
        objs = [tube("cr_" + label + "_u", hip, knee, 0.17, M["leg"]),
                tube("cr_" + label + "_l", knee, ank, 0.14, M["leg"]),
                ball("cr_" + label + "_k", knee, 0.15, M["leg"]),
                box("cr_" + label + "_h", T((hx, hy, 0.08)), (0.32, 0.26, 0.16),
                    M["dark"], rot=(0, 0, th), bevel=0.04)]
        occ = ("body",) if far else ()
        add(join("charA_" + label, objs), label, label, occ=occ, amodal=far)
    # body + belly
    objs = [sphere("cr_body", T((0, 0, 1.72)), (1.45, 0.54, 0.64), M["body"],
                   rot=(0, 0, th)),
            sphere("cr_belly", T((0, -0.05, 1.52)), (1.22, 0.50, 0.48),
                   M["belly"], rot=(0, 0, th))]
    add(join("charA_body", objs), "body", "body")
    # head
    objs = [sphere("cr_head", T((-1.62, 0, 2.02)), (0.54, 0.50, 0.52), M["belly"],
                   rot=(0, 0, th)),
            box("cr_snout", T((-2.12, 0, 1.88)), (0.55, 0.48, 0.40), M["muzzle"],
                rot=(0, 0, th), bevel=0.06),
            ball("cr_nose", T((-2.36, 0, 1.95)), 0.11, M["dark"]),
            ball("cr_eye_f", T((-1.85, 0.36, 2.14)), 0.07, M["dark"]),
            ball("cr_eye_n", T((-1.85, -0.36, 2.14)), 0.07, M["dark"])]
    add(join("charA_head", objs), "head", "head")
    # horns
    for pid, sy in (("horn_1", 1), ("horn_2", -1)):
        h = cone("cr_" + pid, T((-1.48, sy * 0.27, 2.52)), 0.15, 0.03, 0.60,
                 M["horn"], rot=(-sy * 0.35, 0.45, th))
        add(h, "horn", pid)
    # ears (high on head, tips peek above head silhouette from camera)
    for pid, sy in (("ear_far", 1), ("ear_near", -1)):
        e = cone("cr_" + pid, T((-1.45, sy * 0.55, 2.62)), 0.17, 0.03, 0.65,
                 M["ear"], rot=(-sy * 0.40, 0.20, th), scale=(1, 0.45, 1))
        add(e, "ear", pid)
    return "B4", parts, (-0.35, 0, 1.5), cam_pos((-0.35, 0, 1.5), 12, 11.7, 1.1)


def build_B5():
    pose = default_pose()
    pose["arm_left"] = ((-0.58, 0, 2.56), (-0.85, -0.05, 2.02), (-1.00, -0.12, 1.55))
    pose["arm_right"] = ((0.58, 0, 2.56), (0.82, -0.04, 2.04), (0.85, -0.30, 1.70))
    pose["hair"] = "long"
    cols = human_cols((0.80, 0.88, 0.72), (0.20, 0.55, 0.35), (0.55, 0.30, 0.65),
                      (0.25, 0.35, 0.30))
    cols["wing"] = ((0.65, 0.45, 0.80), 0.8)
    cols["wing_dark"] = ((0.48, 0.32, 0.62), 0.8)
    cols["tail"] = ((0.35, 0.62, 0.42), 0.85)
    cols["tail_tuft"] = ((0.85, 0.75, 0.30), 0.85)
    parts, ctx = build_humanoid("charA", 0, (0, 0), cols, pose)
    add_wing(ctx, "left")
    add_wing(ctx, "right")
    add_tail(ctx, [(0, 0.24, 1.52), (0.42, 0.48, 1.18), (0.88, 0.58, 1.02)])
    add_ear(ctx, "left")
    add_ear(ctx, "right")
    return "B5", parts, (0.2, 0, 1.85), cam_pos((0.2, 0, 1.85), 18, 7.4, 0.9)


def build_B6():
    pose_a = default_pose()
    parts_a, ctx_a = build_humanoid("charA", 0, (-1.05, 0.25),
        human_cols((0.93, 0.68, 0.52), (0.30, 0.16, 0.06), (0.08, 0.55, 0.58),
                   (0.18, 0.22, 0.48)), pose_a)
    pose_b = default_pose()
    pose_b["arm_left"] = ((-0.58, 0, 2.56), (-1.18, -0.02, 2.56), (-1.80, -0.04, 2.56))
    pose_b["hair"] = "long"
    parts_b, ctx_b = build_humanoid("charB", 1, (0.55, -0.20),
        human_cols((0.72, 0.48, 0.34), (0.10, 0.08, 0.10), (0.88, 0.52, 0.14),
                   (0.45, 0.20, 0.55)), pose_b)
    parts = parts_a + parts_b
    p = find(parts, "charA_upper_clothing")
    p["occluded_by"] = ["charB:arm_left", "charB:upper_clothing"]
    p["amodal"] = True
    p = find(parts, "charA_arm_right")
    p["occluded_by"] = ["charB:upper_clothing"]
    p["amodal"] = True
    return "B6", parts, (-0.25, 0, 1.85), cam_pos((-0.25, 0, 1.85), 14, 8.6, 0.9)


def build_B7():
    pose = default_pose()
    pose["arm_right"] = ((0.58, 0, 2.56), (1.16, -0.02, 2.56), (1.76, -0.04, 2.56))
    pose["arm_left"] = ((-0.58, 0, 2.56), (-0.94, 0.04, 2.04), (-0.62, -0.30, 1.82))
    pose["leg_left"] = ((-0.23, 0, 1.48), (-0.34, 0, 0.78), (-0.38, 0, 0.16))
    pose["leg_right"] = ((0.23, 0, 1.48), (0.34, 0, 0.78), (0.38, 0, 0.16))
    parts, ctx = build_humanoid("charA", 0, (0, 0),
        human_cols((0.90, 0.66, 0.50), (0.45, 0.25, 0.10), (0.20, 0.65, 0.30),
                   (0.55, 0.40, 0.15)), pose)
    return "B7", parts, (0.45, 0, 1.85), cam_pos((0.45, 0, 1.85), 15, 8.3, 0.9)


def build_B8():
    pose = default_pose()
    pose["arm_left"] = ((-0.58, 0, 2.56), (-1.16, -0.08, 2.54), (-1.78, -0.16, 2.52))
    pose["arm_right"] = ((0.58, 0, 2.56), (0.74, -0.14, 2.00), (0.78, -0.30, 1.52))
    pose["leg_left"] = ((-0.23, 0, 1.48), (-0.29, -0.26, 0.80), (-0.30, -0.46, 0.16))
    pose["leg_right"] = ((0.23, 0, 1.48), (0.27, 0.22, 0.82), (0.28, 0.40, 0.16))
    pose["hair"] = "bun"
    parts, ctx = build_humanoid("charA", 0, (0, 0),
        human_cols((0.86, 0.60, 0.44), (0.12, 0.08, 0.14), (0.30, 0.32, 0.80),
                   (0.35, 0.28, 0.18)), pose)
    add_backpack(ctx)
    return "B8", parts, (-0.35, 0, 1.85), cam_pos((-0.35, 0, 1.85), 26, 7.3, 0.9)


def look_at(obj, target):
    d = Vector(target) - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def setup_render(vt, samples):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.eevee.taa_render_samples = samples
    sc.view_settings.view_transform = vt
    try:
        sc.view_settings.look = "None"
    except Exception:
        pass
    sc.view_settings.exposure = 0.0


def run_scene(build_fn):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene_id, parts, target, pos = build_fn()
    sc = bpy.context.scene
    sc.render.resolution_x = RES_X
    sc.render.resolution_y = RES_Y
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    # ground
    ground_mat = mat_p("ground", (0.64, 0.62, 0.56), 1.0)
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0))
    ground = bpy.context.active_object
    ground.name = "ground"
    ground.data.materials.append(ground_mat)
    # world
    world = bpy.data.worlds.new("world")
    sc.world = world
    world.use_nodes = True
    bgnode = world.node_tree.nodes["Background"]
    bgnode.inputs[0].default_value = (0.50, 0.58, 0.68, 1.0)
    bgnode.inputs[1].default_value = 0.75
    # sun
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 2.2
    sun_data.angle = 0.4
    sun = bpy.data.objects.new("sun", sun_data)
    sc.collection.objects.link(sun)
    sun.location = (4, -3, 8)
    sun.rotation_euler = (math.radians(52), math.radians(8), math.radians(-38))
    # camera
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 50
    cam_data.clip_end = 200
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    cam.location = pos
    look_at(cam, target)
    sc.camera = cam

    def render(fname):
        sc.render.filepath = os.path.join(OUT, fname)
        bpy.ops.render.render(write_still=True)

    setup_render("Standard", 32)
    render(scene_id + "_beauty.png")
    for p in parts:
        p["obj"].hide_render = True
    render(scene_id + "_clean.png")
    for p in parts:
        p["obj"].hide_render = False
    # override pass (unique emission colour per part, Raw view transform)
    setup_render("Raw", 8)
    bgnode.inputs[0].default_value = (0, 0, 0, 1)
    bgnode.inputs[1].default_value = 1.0
    ground.hide_render = True
    pal_mats = []
    for i, p in enumerate(parts):
        m = mat_e("pal_" + str(i), PALETTE[i])
        pal_mats.append(m)
        o = p["obj"]
        o.data.materials.clear()
        o.data.materials.append(m)
    render(scene_id + "_override.png")
    # silhouette pass (all white)
    wm = mat_e("white", (1, 1, 1))
    for p in parts:
        o = p["obj"]
        o.data.materials.clear()
        o.data.materials.append(wm)
    render(scene_id + "_silhouette.png")
    # amodal passes for flagged parts
    amodal_files = {}
    for p in parts:
        if not p["amodal"]:
            continue
        for q in parts:
            q["obj"].hide_render = q is not p
        fn = scene_id + "_amodal_" + p["key"] + ".png"
        render(fn)
        amodal_files[p["key"]] = fn
    for p in parts:
        p["obj"].hide_render = False
    meta_parts = []
    for i, p in enumerate(parts):
        meta_parts.append({
            "key": p["key"], "label": p["label"], "part_id": p["part_id"],
            "character_index": p["character_index"],
            "character_id": p["character_id"],
            "palette": [round(c * 255) for c in PALETTE[i]],
            "occluded_by": p["occluded_by"], "amodal": bool(p["amodal"]),
            "amodal_file": amodal_files.get(p["key"])})
    print("SCENE_DONE " + scene_id + " parts=" + str(len(parts)), flush=True)
    return {"id": scene_id, "width": RES_X, "height": RES_Y,
            "beauty": scene_id + "_beauty.png",
            "clean": scene_id + "_clean.png",
            "override": scene_id + "_override.png",
            "silhouette": scene_id + "_silhouette.png",
            "parts": meta_parts}


def main():
    builders = [build_B1, build_B2, build_B3, build_B4,
                build_B5, build_B6, build_B7, build_B8]
    metas = [run_scene(b) for b in builders]
    with open(os.path.join(OUT, "blender_meta.json"), "w") as f:
        json.dump(metas, f, indent=2)
    print("BLENDER_ALL_DONE")


main()
'''

# ---------------------------------------------------------------- blender host
BLENDER_INFO = {
    "B1": ("easy", [], "Humanoid standing, arms down, hat accessory. Soft "
           "shadows on ground plane."),
    "B2": ("medium", [], "Humanoid walking stride, right arm raised and bent "
           "at the elbow, long hair."),
    "B3": ("hard", [], "Humanoid holding a box (prop) in front of the torso. "
           "Left forearm passes behind the box; torso and both arms are "
           "partly occluded by the prop."),
    "B4": ("medium", ["wings", "horns", "tail"],
           "Quadruped creature facing front-left: body, head with snout, "
           "horns x2, ears x2, wings x2 behind body, curled tail, legs x4 "
           "(far legs and far wing partly behind body)."),
    "B5": ("medium", ["wings", "tail", "pointed_ears"],
           "Fantasy humanoid with two back wings, curled tail with tuft, "
           "pointed ears and long hair."),
    "B6": ("hard", [], "Two overlapping humanoids. charB (front) extends its "
           "left arm horizontally across charA's torso; charB torso/arm "
           "occlude charA's torso and right arm."),
    "B7": ("medium", [], "Humanoid with right arm extended horizontally "
           "(structural lane pose), left hand on hip, wide stance."),
    "B8": ("medium", [], "Humanoid walking with left arm extended horizontally, "
           "backpack (peeking right of torso / above shoulders) and hair bun."),
}


def decode_override(png_path: Path, palette):
    """Nearest-palette decode. Returns (labels int32 HxW (-1 bg), confusion_px)."""
    arr = np.asarray(Image.open(png_path).convert("RGB")).astype(np.int32)
    pal = np.asarray(palette, dtype=np.int32)  # (N,3) bytes
    flat = arr.reshape(-1, 3)
    idx = np.empty(flat.shape[0], dtype=np.int32)
    mind = np.empty(flat.shape[0], dtype=np.int32)
    step = 65536
    for s in range(0, flat.shape[0], step):
        chunk = flat[s:s + step]
        dists = ((chunk[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
        idx[s:s + step] = np.argmin(dists, axis=1)
        mind[s:s + step] = np.min(dists, axis=1)
    bg = arr.max(axis=2).reshape(-1) <= 16
    labels = idx.reshape(arr.shape[:2]).copy()
    labels[bg.reshape(arr.shape[:2])] = -1
    confusion = int(((mind > 1600) & ~bg).sum())  # min dist > 40 (squared 1600)
    return labels, confusion


def build_blender(blender_bin: str):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    script = WORK_DIR / "blender_gen.py"
    script.write_text(BLENDER_SRC)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [blender_bin, "--background", "--factory-startup", "--python",
         str(script), "--", str(WORK_DIR)],
        capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])
    print(tail)
    if proc.returncode != 0 or not (WORK_DIR / "blender_meta.json").exists():
        raise RuntimeError(f"blender failed rc={proc.returncode} (see output above)")
    metas = json.loads((WORK_DIR / "blender_meta.json").read_text())
    entries = []
    report = []
    for meta in metas:
        sid = meta["id"]
        labels, confusion = decode_override(
            WORK_DIR / meta["override"],
            [p["palette"] for p in meta["parts"]])
        sil = np.asarray(Image.open(WORK_DIR / meta["silhouette"])
                         .convert("L")) > 128
        union = labels >= 0
        mismatch = int((union ^ sil).sum())
        sdir = DATA_DIR / sid
        rel = f"validation/data/programmatic/{sid}"
        sdir.mkdir(parents=True, exist_ok=True)
        save_rgb(Image.open(WORK_DIR / meta["beauty"]), sdir / "image.png")
        save_rgb(Image.open(WORK_DIR / meta["clean"]), sdir / "clean_plate.png")
        multi = len({p["character_index"] for p in meta["parts"]}) > 1
        mparts, areas = [], {}
        for i, p in enumerate(meta["parts"]):
            vis = labels == i
            area = int(vis.sum())
            areas[p["key"]] = area
            if area == 0:
                raise AssertionError(f"{sid}/{p['key']}: empty visible mask")
            stem = p["part_id"]
            if multi:
                stem = f"{p['character_id']}_{stem}"
            save_mask(vis, sdir / "masks" / f"{stem}.png")
            vf = None
            occluded_by = p["occluded_by"]
            if p.get("amodal_file"):
                amodal = np.asarray(Image.open(WORK_DIR / p["amodal_file"])
                                    .convert("L")) > 10
                na = int(amodal.sum())
                vf = round(min(1.0, area / na), 4) if na else None
                # exact occluders: other parts whose visible mask overlaps
                # this part's amodal (solo) mask
                derived = []
                thresh = max(25, int(0.01 * na))
                for j, q in enumerate(meta["parts"]):
                    if j != i and int((amodal & (labels == j)).sum()) > thresh:
                        lbl = (f"{q['character_id']}:{q['label']}" if multi
                               else q["label"])
                        if lbl not in derived:
                            derived.append(lbl)
                occluded_by = derived
            mparts.append({
                "label": p["label"], "character_index": p["character_index"],
                "character_id": p["character_id"], "part_id": p["part_id"],
                "mask": f"{rel}/masks/{stem}.png", "visible_fraction": vf,
                "occluded_by": occluded_by})
        difficulty, unusual, notes = BLENDER_INFO[sid]
        notes += (f" GT method: material-override pass (unique emission "
                  f"colour per part, Raw view transform, nearest-palette "
                  f"decode; decode_confusion_px={confusion}, "
                  f"union_vs_silhouette_mismatch_px={mismatch}).")
        entries.append({
            "id": sid, "category": "render3d", "source": SOURCE,
            "licence": LICENCE, "image": f"{rel}/image.png",
            "width": meta["width"], "height": meta["height"],
            "n_characters": len({p["character_index"] for p in meta["parts"]}),
            "parts": mparts, "unusual_anatomy": unusual,
            "difficulty": difficulty, "annotation_status": "programmatic_exact",
            "annotator": ANNOTATOR, "clean_plate": f"{rel}/clean_plate.png",
            "gt_method": "blender_material_override_pass",
            "notes": notes})
        report.append((sid, len(mparts), areas, confusion, mismatch))
        ys, xs = np.where(union)
        margin = (int(xs.min()), int(ys.min()), int(labels.shape[1] - 1 - xs.max()),
                  int(labels.shape[0] - 1 - ys.max()))
        print(f"[{sid}] parts={len(mparts)} confusion_px={confusion} "
              f"union_vs_silhouette_mismatch_px={mismatch} "
              f"union_bbox_margin_px(L,T,R,B)={margin}")
        for k, v in areas.items():
            print(f"    {k}: {v}")
    print(f"blender elapsed: {elapsed:.1f}s")
    return entries


# ---------------------------------------------------------------- self-check
def self_check(entries):
    failures = []
    for e in entries:
        img = Image.open(REPO / e["image"])
        total = 0
        for p in e["parts"]:
            mp = REPO / p["mask"]
            if not mp.exists():
                failures.append(f"{e['id']}/{p['part_id']}: mask missing")
                continue
            m = Image.open(mp)
            if m.size != img.size:
                failures.append(f"{e['id']}/{p['part_id']}: mask size "
                                f"{m.size} != image {img.size}")
            vals = set(np.unique(np.asarray(m.convert("L"))).tolist())
            if not vals <= {0, 255}:
                failures.append(f"{e['id']}/{p['part_id']}: mask values {vals}")
            if int((np.asarray(m.convert("L")) > 0).sum()) == 0:
                failures.append(f"{e['id']}/{p['part_id']}: empty mask")
        if e.get("clean_plate") and not (REPO / e["clean_plate"]).exists():
            failures.append(f"{e['id']}: clean plate missing")
    if failures:
        raise AssertionError("self-check failed:\n" + "\n".join(failures))
    print(f"self-check OK: {sum(len(e['parts']) for e in entries)} masks "
          f"across {len(entries)} entries")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-blender", action="store_true",
                    help="pixel/flat lanes only (dev iteration)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep validation/data/programmatic/_work")
    ap.add_argument("--blender", default=shutil.which("blender") or "/usr/bin/blender")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    entries += build_pixel()
    for e in entries:
        print(f"[{e['id']}] pixel parts={len(e['parts'])} "
              f"vf={[p['visible_fraction'] for p in e['parts']]}")
    entries += build_flat()
    for e in entries[len(entries) - 4:]:
        print(f"[{e['id']}] flat parts={len(e['parts'])} "
              f"vf={[p['visible_fraction'] for p in e['parts']]}")
    if not args.skip_blender:
        entries += build_blender(args.blender)
    entries.sort(key=lambda e: ({"render3d": 0, "pixel_art": 1,
                                 "illustration_flat": 2}[e["category"]], e["id"]))
    MANIFEST_PATH.write_text(json.dumps(entries, indent=2) + "\n")
    print(f"manifest: {MANIFEST_PATH} ({len(entries)} entries)")
    self_check(entries)
    if not args.keep_work and WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    total = sum(f.stat().st_size for f in DATA_DIR.rglob("*") if f.is_file())
    print(f"total data size: {total / 1e6:.2f} MB under {DATA_DIR} "
          f"(budget 12 MB)")
    print(f"generator runtime: {time.perf_counter() - t0:.1f}s")
    print("scenes:", ", ".join(f"{e['id']}({len(e['parts'])}p)"
                               for e in entries))


if __name__ == "__main__":
    main()
