#!/usr/bin/env python3
"""
Birthday-magazine front cover around the mosaic portrait.

    python3 mosaic/magazine.py mosaic/magazine.json      # -> mosaic/out/magazine.png (+ _preview.jpg)
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cover import font, mosaic_image  # noqa: E402


def background(W, H, top, bottom):
    t = np.linspace(0, 1, H)[:, None, None]
    arr = np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t
    arr = np.repeat(arr, W, axis=1)
    y, x = np.mgrid[0:H, 0:W]
    d = ((x - W / 2) / W) ** 2 + ((y - H * 0.45) / H) ** 2
    arr *= (1 - 0.35 * d)[..., None]
    arr += np.random.default_rng(5).normal(0, 2.0, (H, W, 1))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def contour_swirl(W, H, cx, cy, U, flip=1, n=22, alpha=60):
    """Fine flowing contour lines (like the reference's corner swirls)."""
    layer = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(layer)
    for i in range(n):
        r = (120 + i * 9) * U
        pts = []
        for a in np.linspace(0, 2 * np.pi, 240):
            wob = 1 + 0.18 * np.sin(3 * a + i * 0.25) + 0.08 * np.sin(5 * a - i * 0.4)
            pts.append((cx + flip * r * wob * np.cos(a) * 1.25, cy + r * wob * np.sin(a) * 0.8))
        d.line(pts + [pts[0]], fill=alpha, width=max(1, int(0.9 * U)))
    return layer


def text_block(d, x, y, lines, f, fill, align="left", lh=1.08):
    for ln in lines:
        anchor = {"left": "la", "right": "ra", "center": "ma"}[align]
        d.text((x, y), ln, font=f, fill=fill, anchor=anchor)
        y += int(f.size * lh)
    return y


def barcode(d, x, y, w, h, U, fill, seed=50):
    rng = np.random.default_rng(seed)
    cx = x
    while cx < x + w:
        bw = rng.choice([1, 1, 2, 3]) * max(1, int(1.6 * U))
        if rng.random() > 0.35:
            d.rectangle([cx, y, cx + bw - 1, y + h], fill=fill)
        cx += bw + max(1, int(1.6 * U))


def render(mc):
    W, H = mc.get("size", [2480, 3508])
    U = W / 1000.0
    navy_top, navy_bot = mc.get("bg_top", [30, 44, 62]), mc.get("bg_bottom", [16, 24, 36])
    img = background(W, H, navy_top, navy_bot)
    white = tuple(mc.get("ink", [246, 244, 240]))
    T = mc["text"]

    # corner swirls
    sw = contour_swirl(W, H, int(-60 * U), int(260 * U), U, 1)
    sw2 = contour_swirl(W, H, int(W + 60 * U), int(110 * U), U, -1, alpha=45)
    img.paste(Image.new("RGB", (W, H), white), (0, 0), Image.fromarray(np.maximum(np.asarray(sw), np.asarray(sw2))))

    d = ImageDraw.Draw(img)
    L = mc.get("layout", {})
    m = int(70 * U)
    gy = lambda k, v: int(L.get(k, v) * U)
    fi = lambda sz: font("PlayfairDisplay-Italic.ttf", sz, 500)
    red = tuple(mc.get("accent_rgb", [205, 32, 40]))

    # ---- top line
    f_small = font("Poppins-Regular.ttf", 17 * U)
    d.text((m, gy("top_y", 48)), T["top_left"], font=f_small, fill=white)
    d.text((W - m, gy("top_y", 48)), T["top_right"], font=f_small, fill=white, anchor="ra")

    # ---- masthead: sized by cap height, letter-spaced to the full width
    cap = gy("masthead_cap", 165)
    fm = font("PlayfairDisplay.ttf", cap / 0.708, mc.get("masthead_weight", 500))
    word = T["masthead"]
    glyphs = sum(d.textlength(ch, font=fm) for ch in word)
    track = max(0, ((W - 2 * m) - glyphs) / max(1, len(word) - 1))
    base = gy("masthead_base", 300)
    x = m
    for ch in word:
        d.text((x, base), ch, font=fm, fill=white, anchor="ls")
        x += d.textlength(ch, font=fm) + track

    # ---- rules + subtitle
    sy = gy("subtitle_y", 345)
    fs = font("Poppins-Regular.ttf", 28 * U)
    stw = sum(d.textlength(ch, font=fs) for ch in T["subtitle"]) + 4 * U * (len(T["subtitle"]) - 1)
    gap, lw = int(22 * U), max(2, int(1.6 * U))
    d.line([(m, sy), (W // 2 - stw / 2 - gap, sy)], fill=white, width=lw)
    d.line([(W // 2 + stw / 2 + gap, sy), (W - m, sy)], fill=white, width=lw)
    x = W // 2 - stw / 2
    for ch in T["subtitle"]:
        d.text((x, sy), ch, font=fs, fill=white, anchor="lm")
        x += d.textlength(ch, font=fs) + 4 * U

    # ---- mosaic: head centred, bottom sits on the bottom band
    cc = {"background": navy_bot, "mosaic_config": mc.get("mosaic_config", "config.json"),
          "mosaic_overrides": mc.get("mosaic_overrides", {})}
    mos, mmask = mosaic_image(cc)
    top = gy("mosaic_top", 375)
    bottom = H if mc.get("bleed_bottom") else H - gy("bottom_band", 175)
    s_ = min((bottom - top) / mos.height, gy("mosaic_max_width", 900) / mos.width)
    s_ *= mc.get("zoom", 1.0)                         # zoom in: extra height runs off the bottom edge
    edge = None
    if mc.get("edge_to_edge") and mc.get("bleed_bottom"):
        # grow until the body, where it meets the bottom edge, spans the full page width
        base = np.asarray(mmask) > 128
        for _ in range(60):
            row = min(base.shape[0] - 1, int((H - top) / s_) - 1)
            xs = np.where(base[row])[0]
            if len(xs) and (xs.max() - xs.min()) * s_ >= W * 1.01:
                edge = ((xs.min() + xs.max()) / 2) * s_
                break
            s_ *= 1.02
    mos = mos.resize((int(mos.width * s_), int(mos.height * s_)), Image.LANCZOS)
    mmask = mmask.resize(mos.size, Image.LANCZOS)
    mm = np.asarray(mmask) > 128
    sh = int(np.argmax(mm.sum(axis=1) > 0.62 * mos.width))
    cols = np.where(mm[: max(1, int(sh * 0.6))].any(axis=0))[0]      # head only, not neck or shoulders
    head_c = (cols.min() + cols.max()) / 2
    mx = int(W / 2 - head_c)
    if mos.width <= W - m:
        mx = max(m // 2, min(mx, W - m // 2 - mos.width))
    if edge is not None:
        mx = int(W / 2 - edge)                          # centre on the bottom edge
    my = top if mc.get("bleed_bottom") else bottom - mos.height
    side_tiles = []
    if mc.get("side_fill") and mc.get("bleed_bottom"):
        # extra photo tiles beside the body at the bottom, out to both page edges
        import random as _r
        import poster as _p
        pool = _p.fill_pool(json.load(open(os.path.join(HERE, mc.get("mosaic_config", "config.json")))).get("fill_photos"))
        rng_ = _r.Random(21)
        g_ = max(2, int(mc.get("gutter", 5) * U))
        mmb = np.asarray(mmask) > 128
        r_end = min(mmb.shape[0], H - my)                 # rows that are actually on the page
        vis = mmb[:r_end]
        lefts = np.array([np.argmax(r) if r.any() else 10 ** 6 for r in vis])
        rights = np.array([len(r) - 1 - np.argmax(r[::-1]) if r.any() else -1 for r in vis])
        lo = int(r_end * 0.5)
        min_l, max_r = lefts[lo:].min(), rights[lo:].max()
        ys = np.where(lefts[lo:] <= min_l + 6 * U)[0]
        y_start = lo + (ys[0] if len(ys) else 0)
        y0 = my + y_start
        left_edge, right_edge = mx + min_l, mx + max_r
        regions = [(0, y0, left_edge - g_, H), (right_edge + g_, y0, W, H)]
        k = 0
        tones = mc.get("side_tones", ["natural", "gray", "natural", "crimson", "natural", "gray"])
        for (x0, yy0, x1, y1) in regions:
            if x1 - x0 < 40 * U:
                continue
            for (tx, ty, tw, th) in _p.split_tiles((0, 0, x1 - x0, y1 - yy0), rng_, int(60 * U), int(200 * U)):
                if tw <= g_ * 2 or th <= g_ * 2 or not pool:
                    continue
                ph = pool[(k * 7 + 3) % len(pool)]
                tile = _p.cover(_p.load(ph["photo"]), tw - g_, th - g_, tuple(ph.get("focus", [0.5, 0.35])))
                _p.REMAP.clear()
                side_tiles.append((_p.tone_image(tile, tones[k % len(tones)]), (x0 + tx + g_ // 2, yy0 + ty + g_ // 2)))
                k += 1

    glow = Image.new("L", (W, H), 0)
    glow.paste(mmask, (mx, my))
    glow = glow.filter(ImageFilter.GaussianBlur(28 * U)).point(lambda v: int(v * 0.35))
    img.paste(Image.new("RGB", (W, H), (0, 0, 0)), (0, 0), glow)
    img.paste(mos, (mx, my), mmask)
    for t_img, pos in side_tiles:
        img.paste(t_img, pos)
    d = ImageDraw.Draw(img)
    head_l, head_r = mx + cols.min(), mx + cols.max()
    z_top, z_bot = sy + int(40 * U), my + sh
    gapz = int(28 * U)
    lz = (m, z_top, head_l - gapz, z_bot)
    rz = (head_r + gapz, z_top, W - m, z_bot)

    def fit(lines, zone, size, face):
        f = face(size)
        while max(d.textlength(t, font=f) for t in lines) > (zone[2] - zone[0]) and size > 10:
            size *= 0.95
            f = face(size)
        return f

    # ---- left feature: big number + title
    y = lz[1] + int(10 * U)
    fN = fit([T["left_number"]], lz, 110 * U, fi)
    d.text((lz[0], y), T["left_number"], font=fN, fill=white)
    y += int(fN.size * 1.22)
    fL = fit(T["left_title"], lz, 50 * U, fi)
    y = text_block(d, lz[0], y, T["left_title"], fL, white)
    if T.get("left_blurb"):
        y += int(16 * U)
        fb = fit(T["left_blurb"], lz, 16 * U, lambda z: font("Poppins-Light.ttf", z))
        text_block(d, lz[0], y, T["left_blurb"], fb, white, "left", 1.45)

    # ---- right feature (right aligned) with a red accent rule
    y = rz[1] + int(24 * U)
    d.line([(rz[2] - int(90 * U), y - int(20 * U)), (rz[2], y - int(20 * U))], fill=red, width=max(3, int(3 * U)))
    fR = fit(T["right_title"], rz, 46 * U, fi)
    y = text_block(d, rz[2], y, T["right_title"], fR, white, "right", 1.04)
    if T.get("right_blurb"):
        y += int(18 * U)
        fb = fit(T["right_blurb"], rz, 16 * U, lambda z: font("Poppins-Light.ttf", z))
        text_block(d, rz[2], y, T["right_blurb"], fb, white, "right", 1.45)

    # ---- bottom band: barcode left, wish right
    if not mc.get("bleed_bottom"):
        by = bottom + gy("band_pad", 30)
        barcode(d, m, by, int(170 * U), int(62 * U), U, white)
        d.text((m, by + int(70 * U)), T.get("barcode_caption", ""), font=font("Poppins-Regular.ttf", 13 * U), fill=white)
        if T.get("bottom_right"):
            text_block(d, W - m, by - int(6 * U), T["bottom_right"], fi(50 * U), white, "right", 1.04)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=os.path.join(HERE, "magazine.json"))
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "out", "magazine.png"))
    a = ap.parse_args()
    mc = json.load(open(a.config))
    img = render(mc)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    img.save(a.out, dpi=(mc.get("dpi", 300),) * 2)
    prev = os.path.splitext(a.out)[0] + "_preview.jpg"
    img.resize((img.width // 3, img.height // 3), Image.LANCZOS).save(prev, quality=90)
    print("saved", a.out, "and", prev)


if __name__ == "__main__":
    main()
