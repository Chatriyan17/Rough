#!/usr/bin/env python3
"""
"Split portrait" collage poster.

  * cream paper background with grain
  * one big black-and-white cut-out portrait; the face stays whole
  * a grid of panels laid over the hair / body, clipped exactly to the silhouette
  * each panel is either another photo or a zoomed detail of the hero (eye, beard, ear...)
  * panels are black-and-white or red halftone duotone

Usage:
  python3 mosaic/split_poster.py mosaic/split_config.json [--debug] [-o out.png]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from poster import HERE, cover, load

PAPER = (236, 231, 220)
INK = (18, 16, 16)
RED = (196, 44, 36)


# --------------------------------------------------------------------------- tones
def to_gray(img, contrast=1.35, gamma=1.0):
    g = ImageOps.autocontrast(img.convert("L"), cutoff=0.5)
    a = np.asarray(g, np.float32) / 255.0
    a = np.clip((a - 0.5) * contrast + 0.5, 0, 1) ** gamma
    return a


def halftone(a, period=7.0, angle=45, strength=0.55):
    """Blend a rotated dot screen into a 0..1 luminance array."""
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.deg2rad(angle)
    u = (xx * np.cos(t) + yy * np.sin(t)) * 2 * np.pi / period
    v = (-xx * np.sin(t) + yy * np.cos(t)) * 2 * np.pi / period
    screen = (np.cos(u) * np.cos(v)) * 0.5 + 0.5            # 0..1
    dots = np.clip((a - screen) * 4 + 0.5, 0, 1)            # hard-ish dots
    return a * (1 - strength) + dots * strength


def colorize(a, tone, U=1.0):
    if tone == "red":
        a = halftone(a, period=max(4.0, 6.5 * U))
        lo, mid, hi = np.array((22, 8, 8), np.float32), np.array(RED, np.float32), np.array((236, 150, 130), np.float32)
        m = 0.5
        t1 = np.clip(a / m, 0, 1)[..., None]
        t2 = np.clip((a - m) / (1 - m), 0, 1)[..., None]
        out = np.where(a[..., None] < m, lo + (mid - lo) * t1, mid + (hi - mid) * t2)
    else:
        lo, hi = np.array(INK, np.float32), np.array((244, 241, 234), np.float32)
        out = lo + (hi - lo) * a[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def add_grain(img, amount=9, seed=3):
    arr = np.asarray(img, np.float32)
    n = np.random.default_rng(seed).normal(0, amount, arr.shape[:2])[..., None]
    return Image.fromarray(np.clip(arr + n, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------- render
def render(cfg, debug=False):
    W, H = cfg.get("size", [2400, 3200])
    U = W / 1000.0
    gut = max(2, round(cfg.get("gutter", 5) * U))

    # hero: original photo + its cut-out
    hcfg = cfg["hero"]
    src_path = hcfg["photo"] if os.path.isabs(hcfg["photo"]) else os.path.join(HERE, hcfg["photo"])
    full = ImageOps.exif_transpose(Image.open(src_path)).convert("RGB")
    cut = load(hcfg["photo"], cutout=True)                    # cropped to silhouette bbox
    a_full = Image.open(src_path + ".cutout.png").getchannel("A")
    bb = a_full.point(lambda v: 255 if v > 20 else 0).getbbox()
    cw, ch = bb[2] - bb[0], bb[3] - bb[1]

    # placement: crop-normalised point `anchor` lands on poster point `at`
    s = hcfg.get("width", 1.25) * W / cw
    ax, ay = hcfg.get("anchor", [0.49, 0.0])
    px, py = hcfg.get("at", [0.5, 0.03])
    ox, oy = px * W - ax * cw * s, py * H - ay * ch * s

    def to_poster(cx, cy):
        return ox + cx * cw * s, oy + cy * ch * s

    hero = cut.resize((round(cw * s), round(ch * s)), Image.LANCZOS)
    hero = hero.filter(ImageFilter.UnsharpMask(radius=2 * U, percent=80, threshold=2))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    layer.paste(hero, (round(ox), round(oy)))
    sil = layer.getchannel("A").point(lambda v: 255 if v > 110 else 0).filter(ImageFilter.GaussianBlur(0.6 * U))

    poster = Image.new("RGB", (W, H), PAPER)
    gray_hero = colorize(to_gray(layer.convert("RGB"), contrast=hcfg.get("contrast", 1.45)), "gray")
    poster.paste(gray_hero, (0, 0), sil)

    # panels
    paper_layer = Image.new("RGB", (W, H), PAPER)
    labels = []
    for i, p in enumerate(cfg.get("panels", [])):
        x0, y0, x1, y1 = p["box"]
        X0, Y0, X1, Y1 = round(x0 * W), round(y0 * H), round(x1 * W), round(y1 * H)
        pw, ph = X1 - X0 - gut, Y1 - Y0 - gut
        if pw < 4 or ph < 4:
            continue
        if p.get("photo"):
            img = cover(load(p["photo"]), pw, ph, tuple(p.get("focus", [0.5, 0.5])))
            kind = p.get("label", "photo")
        else:
            d = p.get("detail", {"center": [0.5, 0.5], "zoom": 1.0})
            cx, cy = d["center"]
            z = d.get("zoom", 1.0) * s                      # source px -> poster px
            sx = bb[0] + cx * cw
            sy = bb[1] + cy * ch
            rw, rh = pw / z, ph / z
            img = full.crop((round(sx - rw / 2), round(sy - rh / 2), round(sx + rw / 2), round(sy + rh / 2)))
            img = img.resize((pw, ph), Image.LANCZOS)
            if d.get("flip"):
                img = ImageOps.mirror(img)
            kind = p.get("label", "detail")
        tile = colorize(to_gray(img, contrast=p.get("contrast", 1.3)), p.get("tone", "gray"), U)
        # paper gutter then the tile, both clipped to the silhouette (unless free=true)
        clip = sil if not p.get("free") else Image.new("L", (W, H), 255)
        box_mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(box_mask).rectangle([X0, Y0, X1 - 1, Y1 - 1], fill=255)
        poster.paste(paper_layer, (0, 0), Image.fromarray(np.minimum(np.asarray(box_mask), np.asarray(clip))))
        tl = Image.new("L", (W, H), 0)
        tl.paste(255, (X0 + gut // 2, Y0 + gut // 2, X0 + gut // 2 + pw, Y0 + gut // 2 + ph))
        m = Image.fromarray(np.minimum(np.asarray(tl), np.asarray(clip)))
        canvas = Image.new("RGB", (W, H))
        canvas.paste(tile, (X0 + gut // 2, Y0 + gut // 2))
        poster.paste(canvas, (0, 0), m)
        labels.append((X0, Y0, p.get("label", f"P{i + 1}"), kind))

    # optional thin cuts through untouched areas (like the hair lines in the reference)
    for ln in cfg.get("cuts", []):
        (xa, ya), (xb, yb) = ln
        cm = Image.new("L", (W, H), 0)
        ImageDraw.Draw(cm).line([(xa * W, ya * H), (xb * W, yb * H)], fill=255, width=gut)
        poster.paste(paper_layer, (0, 0), Image.fromarray(np.minimum(np.asarray(cm), np.asarray(sil))))

    # optional text
    for t in cfg.get("texts", []):
        d = ImageDraw.Draw(poster)
        f = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", int(t.get("size", 30) * U))
        d.text((t["x"] * W, t["y"] * H), t["text"], font=f, fill=tuple(t.get("color", INK)),
               anchor=t.get("anchor", "la"))

    poster = add_grain(poster, cfg.get("grain", 9))

    if debug:
        d = ImageDraw.Draw(poster)
        f = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", int(16 * U))
        for X0, Y0, lab, kind in labels:
            d.text((X0 + 10, Y0 + 8), f"{lab} ({kind})", font=f, fill=(255, 230, 0), stroke_width=3,
                   stroke_fill=(0, 0, 0))
    return poster


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    img = render(cfg, a.debug)
    out = a.out or os.path.join(HERE, "out", "split_poster.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    img.save(out, dpi=(cfg.get("dpi", 133),) * 2)
    prev = os.path.splitext(out)[0] + "_preview.jpg"
    img.resize((img.width // 3, img.height // 3), Image.LANCZOS).save(prev, quality=88)
    print("saved", out, "and", prev)


if __name__ == "__main__":
    main()
