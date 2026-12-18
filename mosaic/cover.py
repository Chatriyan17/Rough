#!/usr/bin/env python3
"""
Classic-memoir book cover built around the mosaic portrait.

    python3 mosaic/cover.py mosaic/cover.json        # -> mosaic/out/cover.png (+ _preview.jpg)

Text, colours and size live in cover.json; the mosaic itself comes from config.json.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poster  # noqa: E402

FONTS = os.path.join(HERE, "fonts")


def font(name, size, weight=None):
    f = ImageFont.truetype(os.path.join(FONTS, name), int(size))
    if weight:
        f.set_variation_by_axes([weight])
    return f


def spaced_width(draw, text, f, tracking):
    return sum(draw.textlength(ch, font=f) for ch in text) + tracking * (len(text) - 1)


def draw_spaced(draw, cx, y, text, f, fill, tracking=0):
    """Centred text with letter-spacing (tracking in px)."""
    x = cx - spaced_width(draw, text, f, tracking) / 2
    for ch in text:
        draw.text((x, y), ch, font=f, fill=fill)
        x += draw.textlength(ch, font=f) + tracking


def gold_fill(size, rng):
    """Metallic gold: soft vertical sheen plus fine grain."""
    w, h = size
    t = np.linspace(0, 1, h)[:, None]
    dark, mid, light = np.array([150, 108, 40]), np.array([196, 152, 72]), np.array([236, 210, 140])
    band = np.where(t < 0.45, dark + (light - dark) * (t / 0.45), light + (mid - light) * ((t - 0.45) / 0.55))
    sheen = 0.5 + 0.5 * np.sin(np.linspace(0, 9 * np.pi, h))[:, None] * 0.08
    img = np.repeat(band[:, None, :], w, axis=1) * (0.95 + sheen[..., None] * 0.1)
    img += rng.normal(0, 7, (h, w, 1))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def stamp(cover, layer_mask, colour, rng):
    """Paint a mask onto the cover, either in flat ink or in gold foil."""
    if colour == "gold":
        cover.paste(gold_fill(cover.size, rng), (0, 0), layer_mask)
    else:
        cover.paste(Image.new("RGB", cover.size, tuple(colour)), (0, 0), layer_mask)


def linen(size, base, rng):
    w, h = size
    arr = np.ones((h, w, 3), np.float32) * np.array(base, np.float32)
    rows = rng.normal(0, 1.8, (h, 1, 1))
    cols = rng.normal(0, 1.8, (1, w, 1))
    fine = rng.normal(0, 2.2, (h, w, 1))
    arr += rows + cols + fine
    y, x = np.mgrid[0:h, 0:w]                              # gentle vignette
    d = ((x - w / 2) / w) ** 2 + ((y - h / 2) / h) ** 2
    arr *= (1 - 0.10 * d)[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def mosaic_image(cc):
    cfg = json.load(open(os.path.join(HERE, cc.get("mosaic_config", "config.json"))))
    cfg = copy.deepcopy(cfg)
    bg = cc["background"]
    pal = cfg.setdefault("palettes", {}).setdefault(cfg.get("palette", "natural"), {})
    pal["background"] = bg
    pal["paper_texture"] = 0
    pal.update(cc.get("mosaic_overrides", {}))
    img = poster.render(cfg)
    arr = np.asarray(img, np.int16)
    diff = np.abs(arr - np.array(bg, np.int16)).max(axis=2) > 10
    ys, xs = np.where(diff)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    crop = img.crop(box)
    m = Image.fromarray((diff[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.2))
    return crop, m


def render_cover(cc):
    W, H = cc.get("size", [2400, 3600])
    U = W / 1000.0
    rng = np.random.default_rng(4)
    ink = tuple(cc.get("ink", [38, 32, 30]))
    accent = cc.get("accent", "gold")
    cover = linen((W, H), cc["background"], rng)
    d = ImageDraw.Draw(cover)
    T = cc["text"]

    # ---- double gold border
    m = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(m)
    o1, o2 = int(38 * U), int(50 * U)
    md.rectangle([o1, o1, W - o1, H - o1], outline=255, width=max(2, int(3 * U)))
    md.rectangle([o2, o2, W - o2, H - o2], outline=255, width=max(1, int(1.2 * U)))
    for cx, cy in [(o2, o2), (W - o2, o2), (o2, H - o2), (W - o2, H - o2)]:      # corner diamonds
        r = int(7 * U)
        md.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=255)
    stamp(cover, m, accent, rng)

    cx = W // 2
    # ---- top label + title
    m = Image.new("L", (W, H), 0); md = ImageDraw.Draw(m)
    L = cc.get("layout", {})
    g = lambda k, dflt: int(L.get(k, dflt) * U)
    draw_spaced(md, cx, g("label_y", 95), T["label"].upper(), font("CormorantGaramond.ttf", 30 * U, 600), 255, int(9 * U))
    ornament(md, cx, g("label_rule_y", 150), int(120 * U), U)
    stamp(cover, m, accent, rng)

    f_pre = font("CormorantGaramond-Italic.ttf", 58 * U, 500)
    draw_spaced(d, cx, g("pre_title_y", 165), T["pre_title"], f_pre, ink)
    f_name = font("PlayfairDisplay.ttf", T.get("name_size", 120) * U, 700)
    nw = d.textlength(T["name"], font=f_name)
    if nw > W * 0.80:                                         # shrink long names to fit
        f_name = font("PlayfairDisplay.ttf", T.get("name_size", 120) * U * W * 0.80 / nw, 700)
    d.text((cx, g("name_y", 235)), T["name"], font=f_name, fill=ink, anchor="ma")

    # ---- mosaic portrait
    mos, mmask = mosaic_image(cc)
    top, bottom = int(cc.get("mosaic_top", 400) * U), int(cc.get("mosaic_bottom", 1210) * U)
    maxw = int(cc.get("mosaic_max_width", 780) * U)
    s = min((bottom - top) / mos.height, maxw / mos.width)
    mos = mos.resize((int(mos.width * s), int(mos.height * s)), Image.LANCZOS)
    mmask = mmask.resize(mos.size, Image.LANCZOS)
    mx = cx - mos.width // 2
    shadow = Image.new("L", (W, H), 0)
    shadow.paste(mmask, (mx + int(4 * U), top + int(6 * U)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(10 * U)).point(lambda v: int(v * 0.22))
    cover.paste(Image.new("RGB", (W, H), (90, 70, 50)), (0, 0), shadow)
    cover.paste(mos, (mx, top), mmask)

    # ---- chapter + wish
    y0 = bottom + g("bottom_gap", 28)
    m = Image.new("L", (W, H), 0); md = ImageDraw.Draw(m)
    ornament(md, cx, y0, int(170 * U), U)
    md.text((cx, y0 + g("chapter_dy", 18)), T["chapter"], font=font("PlayfairDisplay-Italic.ttf", 64 * U, 500), fill=255, anchor="ma")
    stamp(cover, m, accent, rng)
    draw_spaced(d, cx, y0 + g("wish_dy", 105), T["wish"].upper(), font("CormorantGaramond.ttf", 34 * U, 600), ink, int(10 * U))
    d.text((cx, y0 + g("from_dy", 160)), T["from"], font=font("CormorantGaramond-Italic.ttf", 36 * U, 500), fill=ink, anchor="ma")
    return cover


def ornament(md, cx, y, half, U):
    """Thin rule with a centred diamond:  ———— ◆ ————"""
    r = int(6 * U)
    lw = max(1, int(1.4 * U))
    md.line([(cx - half, y), (cx - r * 2.2, y)], fill=255, width=lw)
    md.line([(cx + r * 2.2, y), (cx + half, y)], fill=255, width=lw)
    md.polygon([(cx, y - r), (cx + r, y), (cx, y + r), (cx - r, y)], fill=255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=os.path.join(HERE, "cover.json"))
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "out", "cover.png"))
    a = ap.parse_args()
    cc = json.load(open(a.config))
    img = render_cover(cc)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    img.save(a.out, dpi=(cc.get("dpi", 400),) * 2)
    prev = os.path.splitext(a.out)[0] + "_preview.jpg"
    img.resize((img.width // 3, img.height // 3), Image.LANCZOS).save(prev, quality=90)
    print("saved", a.out, "and", prev)


if __name__ == "__main__":
    main()
