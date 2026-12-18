#!/usr/bin/env python3
"""
Mosaic poster generator.

Builds a print poster in the "tiled silhouette" style:
  * a big hero bust made of rectangular tiles separated by white gutters
  * each tile is greyscale, pink duotone or blue duotone
  * some tiles are swapped for other photos
  * cut-out figures float around and over the silhouette
  * a pixel-font title, credit block and small pixel icons at the bottom

Usage:
  python3 mosaic/poster.py mosaic/config.json            # render
  python3 mosaic/poster.py mosaic/config.json --debug    # also number the slots
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------- colours
TONES = {
    "pink": (214, 62, 150),
    "blue": (82, 152, 198),
    "coral": (236, 98, 70),
    "gold": (226, 168, 36),
    "teal": (28, 156, 140),
    "violet": (126, 82, 196),
    "navy": (22, 56, 120),
    "royal": (44, 98, 178),
    "steel": (112, 132, 158),
    "mustard": (204, 166, 40),
    "red": (194, 40, 36),
    "cobalt": (36, 70, 196),
    "crimson": (206, 26, 32),
    "sepia": (150, 140, 122),
    "cyan": (34, 150, 196),
    "deepblue": (20, 82, 156),
    "orange": (228, 112, 22),
    "rust": (150, 48, 18),
    "dustypink": (208, 98, 146),
    "charcoal": (30, 28, 32),
    "flame": (234, 88, 36),
    "pressblue": (58, 108, 178),
    "risosepia": (140, 126, 108),
    "risoblue": (74, 158, 218),
    "risocoral": (238, 108, 80),
}
REMAP = {}            # e.g. {"gray": "steel", "blue": "royal", "pink": "navy"} (set per config)
INK_NOW = [None]
LIGHT_MIX = [0.80]
CONTRAST = [1.15]
NATURAL_SAT = [0.9]    # how far highlights fade towards white (lower = bolder colour)
INK = (22, 16, 26)          # deepest shadow
PAPER = (255, 255, 255)


def tone_image(img, tone, contrast=None):
    """Return an RGB(A) image recoloured as grey, pink or blue duotone."""
    alpha = img.getchannel("A") if img.mode == "RGBA" else None
    tone = REMAP.get(tone, tone)
    contrast = contrast or CONTRAST[0]
    ink = INK_NOW[0] or INK
    g = ImageOps.autocontrast(img.convert("L"), cutoff=1)
    a = np.asarray(g, dtype=np.float32) / 255.0
    a = np.clip((a - 0.5) * contrast + 0.5, 0, 1)
    if tone == "natural":           # real colour, gently graded
        from PIL import ImageEnhance
        res = ImageEnhance.Color(img.convert("RGB")).enhance(NATURAL_SAT[0])
        res = ImageEnhance.Contrast(res).enhance(1.06)
        if alpha is not None:
            res.putalpha(alpha)
        return res
    if tone == "gray" or tone not in TONES:
        lo, hi = np.array(ink, np.float32), np.array((250, 250, 250), np.float32)
        out = lo + (hi - lo) * a[..., None]
    else:
        c = np.array(TONES[tone], np.float32)
        light = c + (np.array(PAPER, np.float32) - c) * LIGHT_MIX[0]
        lo = np.array(ink, np.float32)
        mid = 0.55
        t1 = np.clip(a / mid, 0, 1)[..., None]
        t2 = np.clip((a - mid) / (1 - mid), 0, 1)[..., None]
        out = np.where(a[..., None] < mid, lo + (c - lo) * t1, c + (light - c) * t2)
    res = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")
    if alpha is not None:
        res.putalpha(alpha)
    return res


def cover(img, w, h, focus=(0.5, 0.5)):
    """Scale + crop img to exactly w x h, keeping the focus point in view."""
    iw, ih = img.size
    s = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * s)), max(h, round(ih * s))
    img = img.resize((nw, nh), Image.LANCZOS)
    x = int(np.clip(focus[0] * nw - w / 2, 0, nw - w))
    y = int(np.clip(focus[1] * nh - h / 2, 0, nh - h))
    return img.crop((x, y, x + w, y + h))


# --------------------------------------------------------------------------- images
_REMBG = None


def load(path, cutout=False):
    path = path if os.path.isabs(path) else os.path.join(HERE, path)
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if cutout:
        img = img.convert("RGBA")
        if img.getchannel("A").getextrema() == (255, 255):   # no transparency -> remove bg
            global _REMBG
            if _REMBG is None:
                try:
                    from rembg import remove
                    _REMBG = remove
                except ImportError:
                    sys.exit(f"{path}: needs a transparent PNG (or `pip install rembg`)")
            cache = path + ".cutout.png"
            if os.path.exists(cache):
                img = Image.open(cache).convert("RGBA")
            else:
                img = _REMBG(img)
                img.save(cache)
        bbox = img.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
        if bbox:
            img = img.crop(bbox)
        return img
    return img.convert("RGB")


# --------------------------------------------------------------------------- silhouette
# Default bust outline (normalised to the bust box) used when the hero has no alpha.
BUST = [
    (0.31, 0.00), (0.69, 0.00), (0.72, 0.06), (0.72, 0.30), (0.64, 0.36),
    (0.66, 0.40), (0.86, 0.45), (0.96, 0.52), (1.00, 0.62), (1.00, 1.00),
    (0.00, 1.00), (0.00, 0.62), (0.04, 0.52), (0.14, 0.45), (0.34, 0.40),
    (0.36, 0.36), (0.28, 0.30), (0.28, 0.06),
]


def bust_mask(w, h, hero_rgba=None):
    if hero_rgba is not None:
        return hero_rgba.getchannel("A").resize((w, h)).point(lambda v: 255 if v > 100 else 0)
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).polygon([(x * w, y * h) for x, y in BUST], fill=255)
    return m


def split_tiles(rect, rng, min_side, max_side, depth=0, face=None, mask=None):
    x, y, w, h = rect
    big = max(w, h)
    stop = big < min_side * 2.2 or (big < max_side and rng.random() < 0.28 + depth * 0.05)
    if mask is not None and stop and big >= min_side * 1.6 and w > 0 and h > 0:
        cov = mask[y:y + h, x:x + w].mean()
        if 0.08 < cov < 0.9:      # straddles the outline -> refine so the edge follows the body
            stop = False
    if face and not stop:
        fx0, fy0, fx1, fy1 = face
        ox = max(0, min(x + w, fx1) - max(x, fx0))
        oy = max(0, min(y + h, fy1) - max(y, fy0))
        # keep the face in a few big tiles so it stays readable
        if ox * oy > 0.5 * w * h and big < (fx1 - fx0) * 0.52:
            stop = True
    if stop:
        return [rect]
    vertical = w > h * rng.uniform(0.8, 1.25)
    r = rng.uniform(0.32, 0.68)
    if vertical:
        cut = int(w * r)
        parts = [(x, y, cut, h), (x + cut, y, w - cut, h)]
    else:
        cut = int(h * r)
        parts = [(x, y, w, cut), (x, y + cut, w, h - cut)]
    out = []
    for p in parts:
        out += split_tiles(p, rng, min_side, max_side, depth + 1, face, mask)
    return out


# --------------------------------------------------------------------------- pixel font
F = {
 "A": ["01110","10001","10001","11111","10001","10001","10001"],
 "B": ["11110","10001","10001","11110","10001","10001","11110"],
 "C": ["01111","10000","10000","10000","10000","10000","01111"],
 "D": ["11110","10001","10001","10001","10001","10001","11110"],
 "E": ["11111","10000","10000","11110","10000","10000","11111"],
 "F": ["11111","10000","10000","11110","10000","10000","10000"],
 "G": ["01111","10000","10000","10111","10001","10001","01111"],
 "H": ["10001","10001","10001","11111","10001","10001","10001"],
 "I": ["11111","00100","00100","00100","00100","00100","11111"],
 "J": ["00111","00010","00010","00010","00010","10010","01100"],
 "K": ["10001","10010","10100","11000","10100","10010","10001"],
 "L": ["10000","10000","10000","10000","10000","10000","11111"],
 "M": ["10001","11011","10101","10101","10001","10001","10001"],
 "N": ["10001","11001","10101","10011","10001","10001","10001"],
 "O": ["01110","10001","10001","10001","10001","10001","01110"],
 "P": ["11110","10001","10001","11110","10000","10000","10000"],
 "Q": ["01110","10001","10001","10001","10101","10010","01101"],
 "R": ["11110","10001","10001","11110","10100","10010","10001"],
 "S": ["01111","10000","10000","01110","00001","00001","11110"],
 "T": ["11111","00100","00100","00100","00100","00100","00100"],
 "U": ["10001","10001","10001","10001","10001","10001","01110"],
 "V": ["10001","10001","10001","10001","10001","01010","00100"],
 "W": ["10001","10001","10001","10101","10101","10101","01010"],
 "X": ["10001","10001","01010","00100","01010","10001","10001"],
 "Y": ["10001","10001","01010","00100","00100","00100","00100"],
 "Z": ["11111","00001","00010","00100","01000","10000","11111"],
 "0": ["01110","10011","10101","10101","11001","10001","01110"],
 "1": ["00100","01100","00100","00100","00100","00100","01110"],
 "2": ["01110","10001","00001","00010","00100","01000","11111"],
 "3": ["11110","00001","00001","01110","00001","00001","11110"],
 "4": ["00010","00110","01010","10010","11111","00010","00010"],
 "5": ["11111","10000","11110","00001","00001","10001","01110"],
 "6": ["00110","01000","10000","11110","10001","10001","01110"],
 "7": ["11111","00001","00010","00100","01000","01000","01000"],
 "8": ["01110","10001","10001","01110","10001","10001","01110"],
 "9": ["01110","10001","10001","01111","00001","00010","01100"],
 ".": ["00000","00000","00000","00000","00000","01100","01100"],
 ",": ["00000","00000","00000","00000","01100","00100","01000"],
 "-": ["00000","00000","00000","01110","00000","00000","00000"],
 "!": ["00100","00100","00100","00100","00100","00000","00100"],
 "?": ["01110","10001","00001","00010","00100","00000","00100"],
 "&": ["01100","10010","10100","01000","10101","10010","01101"],
 "'": ["00100","00100","01000","00000","00000","00000","00000"],
 ":": ["00000","01100","01100","00000","01100","01100","00000"],
 " ": ["00000"] * 7,
}


def pixel_text(draw, xy, text, px, color, stripes=True, spacing=1):
    """Draw blocky 5x7 text; px = size of one font pixel. Returns width drawn."""
    x0, y0 = xy
    x = x0
    gap = max(1, round(px * 0.22)) if stripes else 0
    for ch in text.upper():
        glyph = F.get(ch, F["?"])
        for r, row in enumerate(glyph):
            for c, bit in enumerate(row):
                if bit == "1":
                    bx, by = x + c * px, y0 + r * px
                    draw.rectangle([bx, by, bx + px - 1, by + px - 1 - gap], fill=color)
        x += (5 + spacing) * px
    return x - x0 - spacing * px


def pixel_width(text, px, spacing=1):
    return len(text) * (5 + spacing) * px - spacing * px


def pixel_sprite(draw, xy, rows, px, palette):
    x0, y0 = xy
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch in palette:
                draw.rectangle([x0 + c * px, y0 + r * px, x0 + (c + 1) * px - 1, y0 + (r + 1) * px - 1],
                               fill=palette[ch])


ONE_UP = [  # small pixel head icon
    "..pppppp..",
    ".pppppppp.",
    "pppppppppp",
    "pkkppppkkp",
    "pkwkppkwkp",
    "pkkkkkkkkp",
    ".pp.pp.pp.",
    "..pppppp..",
]
BADGE = [  # small pixel bomb / badge
    "......pp....",
    ".....p..p...",
    "....pppp....",
    "..pppppppp..",
    ".pppppppppp.",
    ".ppwppppwpp.",
    ".ppwppppwpp.",
    ".pppppppppp.",
    ".pppwwwwppp.",
    "..pppppppp..",
    "...pppppp...",
]


# --------------------------------------------------------------------------- render
def render(cfg, debug=False):
    W, H = cfg.get("size", [2400, 3600])
    rng = random.Random(cfg.get("seed", 7))
    U = W / 1000.0                                    # layout unit
    pal = cfg.get("palettes", {}).get(cfg.get("palette", ""), {})
    cfg = {**cfg, **pal}
    REMAP.clear(); REMAP.update(cfg.get("tone_remap", {}))
    INK_NOW[0] = tuple(cfg["ink"]) if cfg.get("ink") else None
    LIGHT_MIX[0] = cfg.get("highlight", 0.80)
    CONTRAST[0] = cfg.get("contrast", 1.15)
    NATURAL_SAT[0] = cfg.get("natural_saturation", 0.9)
    bg = tuple(cfg.get("background", PAPER))
    poster = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(poster)
    gutter = max(2, round(cfg.get("gutter", 5) * U))

    # ---- hero bust ---------------------------------------------------------
    bx0, by0, bx1, by1 = [v * s for v, s in zip(cfg.get("bust_box", [0.12, 0.12, 0.88, 0.89]), (W, H, W, H))]
    bw, bh = int(bx1 - bx0), int(by1 - by0)
    hero_cfg = cfg["hero"]
    hero_src = load(hero_cfg["photo"], cutout=hero_cfg.get("silhouette_from_photo", False)) \
        if hero_cfg.get("photo") else None
    if hero_src is None:
        hero_src = placeholder("HERO", 1200, 1600)
    focus = tuple(hero_cfg.get("focus", [0.5, 0.35]))
    if hero_src.mode == "RGBA":
        # keep the cut-out's own proportions, centred in the bust box
        s = min(bw / hero_src.width, bh / hero_src.height) * hero_cfg.get("scale", 1.0)
        hw, hh = int(hero_src.width * s), int(hero_src.height * s)
        canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        canvas.paste(hero_src.resize((hw, hh), Image.LANCZOS), ((bw - hw) // 2, bh - hh))
        hero_rgb = Image.new("RGB", (bw, bh), tuple(cfg["hero"].get("backdrop", [215, 215, 215])))
        hero_rgb.paste(canvas, (0, 0), canvas)
        if cfg.get("clip_to_silhouette"):
            # fill the empty background (e.g. the gap between arm and body) with nearby body colours
            a = np.asarray(canvas.getchannel("A"), np.float32)[..., None] / 255.0
            rgb = np.asarray(canvas.convert("RGB"), np.float32)
            small = (max(1, bw // 16), max(1, bh // 16))
            num = np.asarray(Image.fromarray((rgb * a).astype(np.uint8)).resize(small, Image.BOX)
                             .filter(ImageFilter.GaussianBlur(6)).resize((bw, bh), Image.BICUBIC), np.float32)
            den = np.asarray(Image.fromarray((a[..., 0] * 255).astype(np.uint8)).resize(small, Image.BOX)
                             .filter(ImageFilter.GaussianBlur(6)).resize((bw, bh), Image.BICUBIC), np.float32)[..., None] / 255.0
            fill = np.clip(num / np.maximum(den, 1e-3), 0, 255)
            body = (rgb * a).sum(axis=(0, 1)) / max(1.0, a.sum())          # average body colour
            wgt = np.clip(den / 0.25, 0, 1)
            fill = fill * wgt + body * (1 - wgt)
            hero_rgb = Image.fromarray((rgb * a + fill * (1 - a)).astype(np.uint8))
        mask = bust_mask(bw, bh, canvas)
    else:
        hero_rgb = cover(hero_src, bw, bh, focus)
        mask = bust_mask(bw, bh)
    mask_np = np.asarray(mask) > 0
    clip_mask = None
    if cfg.get("clip_to_silhouette"):
        k = int(cfg.get("close_gaps", 40) * U) | 1       # fill holes like the gap between arm and body
        clip_mask = mask.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k)) if k > 1 else mask
        sm = cfg.get("outline_smooth", 8) * U             # round off bumps (stray hair, ragged shoulder)
        if sm:
            clip_mask = clip_mask.filter(ImageFilter.GaussianBlur(sm)).point(lambda v: 255 if v >= 128 else 0)
    if clip_mask is not None and cfg.get("extend_below"):
        # below this height the body widens into a full-width block (edge-to-edge covers)
        arr = np.array(clip_mask)
        arr[int(bh * cfg["extend_below"]):, :] = 255
        clip_mask = Image.fromarray(arr)
    clip_np = np.asarray(clip_mask) > 0 if clip_mask is not None else mask_np

    face = cfg["hero"].get("face_box", [0.30, 0.08, 0.72, 0.36])   # normalised in bust box
    fx0, fy0, fx1, fy1 = face[0] * bw, face[1] * bh, face[2] * bw, face[3] * bh
    tiles = split_tiles((0, 0, bw, bh), rng, int(cfg.get("min_tile", 45) * U), int(cfg.get("max_tile", 230) * U),
                        face=(fx0, fy0, fx1, fy1), mask=mask_np)

    kept, edge_tiles = [], []
    for (x, y, w, h) in tiles:
        cov = mask_np[y:y + h, x:x + w].mean() if w > 0 and h > 0 else 0
        on_face = not (x + w < fx0 or x > fx1 or y + h < fy0 or y > fy1)
        if cov >= 0.5:
            kept.append({"rect": (x, y, w, h), "face": on_face})
        elif clip_np[y:y + h, x:x + w].mean() >= cfg.get("tile_coverage", 0.5):   # edge tiles (clip mode)
            edge_tiles.append({"rect": (x, y, w, h), "face": on_face, "edge": True})

    # tones for hero tiles
    weights = cfg.get("tone_weights", {"gray": 0.55, "blue": 0.28, "pink": 0.17})
    names, probs = list(weights), list(weights.values())
    face_tones = cfg["hero"].get("face_tones", ["blue", "gray", "gray", "pink"])
    def touching(a, b, pad=4):
        ax, ay, aw, ah = a; bx_, by_, bw_, bh_ = b
        return not (ax + aw + pad < bx_ or bx_ + bw_ + pad < ax or ay + ah + pad < by_ or by_ + bh_ + pad < ay)
    old_names = ["gray", "blue", "pink"]           # keep the main rng sequence stable so photo slots never move
    classic = cfg.get("tone_mode", "classic") == "classic"
    for t in kept:
        tn = rng.choice(face_tones) if t["face"] else rng.choices(old_names, [0.55, 0.28, 0.17])[0]
        if classic:   # 3-colour look: reuse the original draw, remapped to the configured weights
            t["tone"] = tn
    trng = random.Random(cfg.get("tone_seed", 11))
    for t in kept:
        if classic:
            continue
        if t["face"]:
            t["tone"] = trng.choice(face_tones)
            continue
        near = {o["tone"] for o in kept if "tone" in o and o is not t and touching(t["rect"], o["rect"])}
        w_ = [pr * (0.08 if nm in near else 1.0) for nm, pr in zip(names, probs)]
        t["tone"] = trng.choices(names, w_)[0]

    # swap some tiles for the supporting photos (largest non-face tiles, spread out)
    inserts = cfg.get("tile_photos", [])
    candidates = [t for t in kept if not t["face"] and min(t["rect"][2], t["rect"][3]) > 55 * U]
    rng.shuffle(candidates)
    candidates.sort(key=lambda t: -(t["rect"][2] * t["rect"][3]) * rng.uniform(0.4, 1.0))
    for slot, ins in zip(candidates, inserts):
        if "box" not in ins:          # boxed photos are placed freely (see below)
            slot["insert"] = ins

    # tiles hidden under boxed photos / frames
    covers = [ins["box"] for ins in inserts if "box" in ins] + [f["box"] for f in cfg.get("frames", [])]
    for t in kept:
        x, y, w, h = t["rect"]
        for b in covers:
            X0, Y0, X1, Y1 = b[0] * W - bx0, b[1] * H - by0, b[2] * W - bx0, b[3] * H - by0
            ox = max(0, min(x + w, X1) - max(x, X0))
            oy = max(0, min(y + h, Y1) - max(y, Y0))
            if ox * oy > 0.3 * w * h:
                t["covered"] = True

    # auto-fill: spread a pool of photos over the remaining small tiles (largest first)
    pool = fill_pool(cfg.get("fill_photos"))
    if pool:
        free = [t for t in kept if not t["face"] and "insert" not in t and not t.get("covered")
                and min(t["rect"][2], t["rect"][3]) > cfg.get("fill_min_side", 30) * U]
        free.sort(key=lambda t: -(t["rect"][2] * t["rect"][3]))
        if cfg.get("fill_repeat", False):
            pool = (pool * (len(free) // len(pool) + 1))[:len(free)]
        tone_cycle = cfg.get("fill_tones")
        for k, (slot, ph) in enumerate(zip(free, pool)):
            tone = tone_cycle[k % len(tone_cycle)] if tone_cycle else slot["tone"]
            slot["insert"] = {"photo": ph["photo"], "focus": ph.get("focus", [0.5, 0.35]),
                              "tone": ph.get("tone", tone), "label": f"F{k + 1}",
                              "auto": "tone" not in ph}
        print(f"auto-fill: {len(free)} free tiles, {min(len(free), len(pool))} filled")

    ftones = cfg.get("face_tones") or face_tones       # palette may restyle the face without moving slots
    if cfg.get("face_tones"):
        frng = random.Random(13)
        for t in kept:
            if t["face"]:
                t["tone"] = frng.choice(ftones)
    # edge tiles join after every random choice above, so photo slots never move
    if edge_tiles:
        erng = random.Random(9)
        for t in edge_tiles:
            t["tone"] = erng.choices(names, probs)[0] if not t["face"] else erng.choice(ftones)
        if cfg.get("fill_edges") and pool:
            # photos for the tiles added by the full-width extension (reusing the fill pool)
            ext_y = bh * cfg.get("extend_below", 1.0)
            ext = [t for t in edge_tiles if t["rect"][1] + t["rect"][3] > ext_y
                   and min(t["rect"][2], t["rect"][3]) > cfg.get("fill_min_side", 30) * U]
            ext.sort(key=lambda t: -(t["rect"][2] * t["rect"][3]))
            for k, t in enumerate(ext):
                ph = pool[k % len(pool)]
                t["insert"] = {"photo": ph["photo"], "focus": ph.get("focus", [0.5, 0.35]),
                               "tone": ph.get("tone", t["tone"]), "label": f"E{k + 1}", "auto": "tone" not in ph}
        kept += edge_tiles

    # balance visible colour area to the target weights (e.g. 60 / 30 / 10)
    if classic and cfg.get("tone_balance", True):
        target = cfg.get("tone_weights", {"gray": 0.6, "blue": 0.3, "pink": 0.1})
        vis = [t for t in kept if not t.get("covered")]
        def tone_of(t):
            return t["insert"].get("tone", "gray") if "insert" in t else t["tone"]
        area = {k: 0.0 for k in target}
        for t in vis:
            area[tone_of(t)] = area.get(tone_of(t), 0) + t["rect"][2] * t["rect"][3]
        for ins in inserts:
            if "box" in ins:
                b = ins["box"]; area[ins.get("tone", "gray")] += (b[2] - b[0]) * W * (b[3] - b[1]) * H
        for f_ in cfg.get("frames", []):
            b = f_["box"]; area[f_.get("tone", "gray")] += (b[2] - b[0]) * W * (b[3] - b[1]) * H
        total = sum(area.values())
        movable = [t for t in vis if not t["face"] and ("insert" not in t or t["insert"].get("auto"))]
        trng = random.Random(5)
        trng.shuffle(movable)
        for t in movable:
            cur = tone_of(t)
            over = area[cur] / total - target.get(cur, 0)
            if over <= 0.01:
                continue
            need = max(target, key=lambda k: target[k] - area[k] / total)
            if target[need] - area[need] / total <= 0.01:
                break
            a_ = t["rect"][2] * t["rect"][3]
            area[cur] -= a_; area[need] += a_
            if "insert" in t:
                t["insert"]["tone"] = need
            else:
                t["tone"] = need
        print("colour split:", {k: f"{100 * v / total:.0f}%" for k, v in area.items()})

    for i, t in enumerate(kept):
        x, y, w, h = t["rect"]
        iw, ih = w - gutter, h - gutter
        if iw <= 2 or ih <= 2:
            continue
        if "insert" in t:
            ins = t["insert"]
            src = load(ins["photo"]) if ins.get("photo") else placeholder(ins.get("label", "PHOTO"), 800, 800)
            tile = cover(src, iw, ih, tuple(ins.get("focus", [0.5, 0.4])))
            tile = tone_image(tile, ins.get("tone", rng.choice(["pink", "blue", "gray"])))
        else:
            tile = tone_image(hero_rgb.crop((x, y, x + iw, y + ih)), t["tone"])
        poster.paste(tile, (int(bx0 + x + gutter / 2), int(by0 + y + gutter / 2)))
        t["id"] = i

    # ---- tile photos with their own box (e.g. a wide photo spanning several tiles)
    for ins in inserts:
        if "box" not in ins:
            continue
        x0, y0, x1, y1 = [int(v * s_) for v, s_ in zip(ins["box"], (W, H, W, H))]
        draw.rectangle([x0 - gutter, y0 - gutter, x1 + gutter - 1, y1 + gutter - 1], fill=bg)
        src = load(ins["photo"]) if ins.get("photo") else placeholder(ins.get("label", "PHOTO"), 800, 450)
        if ins.get("crop"):           # zoom: [x0, y0, x1, y1] as fractions of the source photo
            cx0, cy0, cx1, cy1 = ins["crop"]
            src = src.crop((int(cx0 * src.width), int(cy0 * src.height), int(cx1 * src.width), int(cy1 * src.height)))
        tile = tone_image(cover(src, x1 - x0, y1 - y0, tuple(ins.get("focus", [0.5, 0.5]))), ins.get("tone", "gray"))
        poster.paste(tile, (x0, y0))

    # ---- cut-out figures -------------------------------------------------------
    for c in cfg.get("cutouts", []):
        img = load(c["photo"], cutout=True) if c.get("photo") else placeholder_figure(c.get("label", "CUT"))
        if c.get("flip"):
            img = ImageOps.mirror(img)
        hpx = int(c["height"] * H)
        img = img.resize((max(1, int(img.width * hpx / img.height)), hpx), Image.LANCZOS)
        if c.get("rotate"):
            img = img.rotate(c["rotate"], expand=True, resample=Image.BICUBIC)
        img = tone_image(img, c.get("tone", "gray"))
        if c.get("outline", 0):
            o = int(c["outline"] * U)
            a = img.getchannel("A").filter(ImageFilter.MaxFilter(o * 2 + 1))
            halo = Image.new("RGBA", img.size, PAPER + (0,))
            halo.putalpha(a)
            pos = (int(c["x"] * W - img.width / 2), int(c["y"] * H - img.height))
            poster.paste(halo, pos, halo)
        pos = (int(c["x"] * W - img.width / 2), int(c["y"] * H - img.height))
        poster.paste(img, pos, img)

    # ---- framed photos (rectangular inserts outside the bust, e.g. group shot) --
    for p in cfg.get("frames", []):
        x0, y0, x1, y1 = p["box"]
        w, h = int((x1 - x0) * W), int((y1 - y0) * H)
        src = load(p["photo"]) if p.get("photo") else placeholder(p.get("label", "FRAME"), 900, 500)
        if p.get("crop"):
            cx0, cy0, cx1, cy1 = p["crop"]
            src = src.crop((int(cx0 * src.width), int(cy0 * src.height), int(cx1 * src.width), int(cy1 * src.height)))
        tile = tone_image(cover(src, w, h, tuple(p.get("focus", [0.5, 0.5]))), p.get("tone", "gray"))
        poster.paste(tile, (int(x0 * W), int(y0 * H)))

    # ---- stickers (pixel word bubbles like "KROWW") ------------------------------
    for s in cfg.get("stickers", []):
        px = max(2, int(s.get("px", 7) * U))
        txt = s["text"]
        layer = Image.new("RGBA", (pixel_width(txt, px) + 4 * px, 11 * px), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rectangle([0, 0, layer.width, layer.height], fill=TONES.get(s.get("bg", "pink"), (214, 62, 150)) + (255,))
        pixel_text(ld, (2 * px, 2 * px), txt, px, PAPER, stripes=False)
        layer = layer.rotate(s.get("rotate", 12), expand=True, resample=Image.NEAREST)
        poster.paste(layer, (int(s["x"] * W), int(s["y"] * H)), layer)

    # ---- top icon -------------------------------------------------------------------
    draw = ImageDraw.Draw(poster)
    pink = TONES["pink"]
    if cfg.get("top_icon", True):
        px = int(5 * U)
        label = cfg.get("top_icon_text", "1-UP")
        total = 10 * px + 3 * px + pixel_width(label, px)
        ix = int(W / 2 - total / 2)
        iy = int(by0 + min(t_["rect"][1] for t_ in kept) - 60 * U)
        pixel_sprite(draw, (ix, iy), ONE_UP, px, {"p": pink, "k": INK, "w": PAPER})
        pixel_text(draw, (ix + 13 * px, iy + px // 2), label, px, pink, stripes=False)

    # ---- title block ----------------------------------------------------------------
    t = cfg.get("title") or {}
    show_title = t.get("show", True) and bool(cfg.get("title"))
    line1, mid, line2 = t.get("line1", "YOUR TITLE"), t.get("middle", "vs."), t.get("line2", "GOES HERE")
    px = int(t.get("px", 9) * U)
    tx = int(t.get("x", 0.06) * W)
    ty = int(t.get("y", 0.905) * H)
    title_right = tx
    if show_title:
        pixel_text(draw, (tx, ty), line1, px, pink)
        ty2 = ty + 9 * px
        mid_font = ImageFont.truetype(font_path(bold=True, italic=True), int(px * 4.5))
        draw.text((tx + int(px * 1.5), ty2 + px), mid, fill=pink, font=mid_font)
        pixel_text(draw, (tx + int(px * 9), ty2), line2, px, pink)
        title_right = tx + max(pixel_width(line1, px), int(px * 9) + pixel_width(line2, px))

    # credits block
    credits = cfg.get("credits", "")
    if credits:
        cx0 = title_right + int(22 * U)
        cx1 = int(W * 0.86)
        cf = ImageFont.truetype(font_path(condensed=True), max(8, int(7.2 * U)))
        wrap_text(draw, credits.upper(), (cx0, ty + int(2 * U)), cx1 - cx0, cf, (150, 150, 150), lh=1.25)

    if cfg.get("badge", True):
        bpx = int(6.5 * U)
        pixel_sprite(draw, (int(W * 0.875), ty + int(4 * U)), BADGE, bpx, {"p": pink, "w": PAPER})

    if debug:
        dfont = ImageFont.truetype(font_path(bold=True), int(14 * U))
        for t_ in kept:
            if "id" in t_:
                x, y, w, h = t_["rect"]
                lbl = t_["insert"].get("label", "IN") if "insert" in t_ else str(t_["id"])
                draw.text((bx0 + x + 6, by0 + y + 4), lbl, fill=(255, 230, 0), font=dfont,
                          stroke_width=2, stroke_fill=(0, 0, 0))

    # double-exposure look: trim the whole mosaic to the hero's real outline (smooth, full body shape)
    if cfg.get("clip_to_silhouette"):
        full = Image.new("L", (W, H), 0)
        soft = clip_mask.filter(ImageFilter.GaussianBlur(cfg.get("edge_softness", 1.5) * U))
        full.paste(soft, (int(bx0), int(by0)))
        fd = ImageDraw.Draw(full)
        for t_ in kept:                                   # photo tiles are never trimmed
            if "insert" in t_ and not t_.get("covered"):
                x, y, w, h = t_["rect"]
                fd.rectangle([bx0 + x, by0 + y, bx0 + x + w, by0 + y + h], fill=255)
        for ins in inserts:
            if "box" in ins:
                b = ins["box"]; fd.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], fill=255)
        for f_ in cfg.get("frames", []):                  # framed photos stay whole
            b = f_["box"]; fd.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], fill=255)
        poster = Image.composite(poster, Image.new("RGB", (W, H), bg), full)

    # light print grain
    if cfg.get("grain", 6):
        n = np.random.default_rng(1).normal(0, cfg["grain"], (H, W, 1))
        arr = np.asarray(poster, np.float32)
        paper = (np.abs(arr - np.array(bg, np.float32)) < 3).all(axis=2, keepdims=True) | (arr > 250).all(axis=2, keepdims=True)
        arr = np.where(paper, arr, np.clip(arr + n, 0, 255))
        if cfg.get("speckle"):        # riso print: tiny ink drop-outs that show the paper through
            sp = np.random.default_rng(3).random((H, W, 1))
            arr = np.where(~paper & (sp > 1 - cfg["speckle"]), arr * 0.45 + np.array(bg, np.float32) * 0.55, arr)
        if cfg.get("paper_texture"):
            pn = np.random.default_rng(2).normal(0, cfg["paper_texture"], (H // 4, W // 4)).astype(np.float32)
            pn = np.asarray(Image.fromarray(pn).resize((W, H), Image.BICUBIC))[..., None]
            arr = np.where(paper, np.clip(arr + pn, 0, 255), arr)
        poster = Image.fromarray(arr.astype(np.uint8))
    if cfg.get("border"):
        b_ = cfg["border"]; bw_ = int(b_.get("width", 18) * U)
        ImageDraw.Draw(poster).rectangle([0, 0, W - 1, H - 1], outline=tuple(b_.get("color", [20, 82, 156])), width=bw_)
    return poster


# --------------------------------------------------------------------------- helpers
def font_path(bold=False, italic=False, condensed=False):
    base = "/usr/share/fonts/truetype/liberation/LiberationSans-"
    if bold and italic:
        return base + "BoldItalic.ttf"
    return base + ("Bold" if bold else "Italic" if italic else "Regular") + ".ttf"


def wrap_text(draw, text, xy, width, font, fill, lh=1.2):
    x, y = xy
    line = ""
    step = int(font.size * lh)
    for word in text.split():
        trial = (line + " " + word).strip()
        if draw.textlength(trial, font=font) > width and line:
            draw.text((x, y), line, font=font, fill=fill)
            y += step
            line = word
        else:
            line = trial
    if line:
        draw.text((x, y), line, font=font, fill=fill)


def fill_pool(spec):
    """fill_photos: a folder path, or a list of paths / {"photo", "focus", "tone"} dicts."""
    if not spec:
        return []
    if isinstance(spec, str):
        d = spec if os.path.isabs(spec) else os.path.join(HERE, spec)
        names = sorted(f for f in os.listdir(d)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and ".cutout." not in f)
        return [{"photo": os.path.join(d, f)} for f in names]
    return [x if isinstance(x, dict) else {"photo": x} for x in spec]


def placeholder(label, w, h):
    img = Image.new("RGB", (w, h))
    arr = np.linspace(60, 200, h, dtype=np.uint8)[:, None].repeat(w, 1)
    img = Image.fromarray(np.stack([arr] * 3, -1))
    d = ImageDraw.Draw(img)
    for i in range(-h, w, 60):
        d.line([(i, 0), (i + h, h)], fill=(120, 120, 120), width=3)
    f = ImageFont.truetype(font_path(bold=True), max(20, w // 8))
    tw = d.textlength(label, font=f)
    d.text(((w - tw) / 2, h / 2 - f.size / 2), label, fill=(255, 255, 255), font=f,
           stroke_width=4, stroke_fill=(0, 0, 0))
    return img


def placeholder_figure(label):
    w, h = 300, 800
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([90, 0, 210, 130], fill=(90, 90, 90, 255))
    d.rounded_rectangle([50, 140, 250, 480], 50, fill=(120, 120, 120, 255))
    d.rectangle([70, 470, 140, 800], fill=(70, 70, 70, 255))
    d.rectangle([160, 470, 230, 800], fill=(70, 70, 70, 255))
    f = ImageFont.truetype(font_path(bold=True), 44)
    tw = d.textlength(label, font=f)
    d.text(((w - tw) / 2, 280), label, font=f, fill=(255, 255, 255, 255), stroke_width=3,
           stroke_fill=(0, 0, 0, 255))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--debug", action="store_true", help="label tile slots")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    with open(a.config) as fh:
        cfg = json.load(fh)
    img = render(cfg, debug=a.debug)
    out = a.out or os.path.join(HERE, "out", "poster.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    img.save(out, dpi=(cfg.get("dpi", 150),) * 2)
    prev = os.path.splitext(out)[0] + "_preview.jpg"
    img.resize((img.width // 3, img.height // 3), Image.LANCZOS).save(prev, quality=88)
    print("saved", out, "and", prev)


if __name__ == "__main__":
    main()
