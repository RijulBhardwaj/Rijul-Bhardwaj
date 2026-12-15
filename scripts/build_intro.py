#!/usr/bin/env python3
"""Build the animated, reel-style intro SVGs for the GitHub profile README.

Usage:
    python3 scripts/build_intro.py path/to/photo.jpg assets/

Writes two files into the output folder:
    intro-hero-dark.svg   intro-hero-light.svg   (pixel portrait + name in contribution squares)

Add --about to also write intro-about-dark.svg and intro-about-light.svg
(a git log --graph style "about" panel, not used in the README by default).

Everything is plain SVG with CSS animations, so GitHub renders it in a README
with no hosting and no JavaScript. The photo works best on a plain light
background (the background is removed by flood-filling from the edges).
Requires Pillow and NumPy.
"""
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

# ---------------------------------------------------------------- content ---
NAME_LINES = ["RIJUL", "BHARDWAJ"]
ROLE = "Forward Deployed AI Engineer"
TAGLINE = "AI Engineer @ Accion Labs  //  LLM-as-a-Judge  //  Agents  //  RAG"
COMMITS = [  # newest first; every line comes from the README's About section
    ("HEAD -> main", "AI Engineer at Accion Labs, forward-deployed for an enterprise client"),
    ("", "build LLM-as-a-Judge evals + multi-agent orchestration (Claude Agent SDK, MCP)"),
    ("", "ship production-readiness assurance: 5 eval lanes, 8 gates, 12 dimensions"),
    ("", "ground AI with RAG + hybrid search, measured results instead of guesses"),
    ("", "certify on AWS, Databricks and Snowflake"),
    ("", "VibeCon 2026: Top 300 of 20,000+ applicants"),
]

# ----------------------------------------------------------------- themes ---
THEMES = {
    "dark": {
        "bg": "#0d1117", "panel": "#0f141b", "stroke": "#30363d",
        "empty": "#161b22", "text": "#e6edf3", "muted": "#7d8590",
        "accent": "#ff3b30",
        "reds": ["#3d0f0d", "#6b1712", "#9e2118", "#d22c20", "#ff3b30", "#ff8278"],
        "invert_portrait": False,
        "faint": "#2a1312",
    },
    "light": {
        "bg": "#ffffff", "panel": "#ffffff", "stroke": "#d0d7de",
        "empty": "#ebedf0", "text": "#1f2328", "muted": "#59636e",
        "accent": "#d1242f",
        "reds": ["#ffd8d3", "#ffaba1", "#ff6b5c", "#e5372a", "#b81d14", "#7d120c"],
        "invert_portrait": True,  # dark hair stays dark on a white page
        "faint": "#f7e3e0",
    },
}
MONO = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,'Liberation Mono',monospace"

# 5x7 pixel font for the name
FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    " ": ["00000"] * 7,
}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --------------------------------------------------------------- portrait ---
def portrait_cells(photo_path, grid=56):
    """Return (grid, list of (col, row, level 0-5)) for foreground cells."""
    im = Image.open(photo_path).convert("RGB")
    im = ImageOps.exif_transpose(im)
    w, h = im.size
    # passport-style crop: a square around the head and shoulders
    side = int(min(w, h * 0.80))
    left = (w - side) // 2
    top = int(h * 0.06)
    im = im.crop((left, top, left + side, top + side))

    # work at 8x the grid size: find the background there, then pool down
    S = grid * 8
    big = np.asarray(im.resize((S, S), Image.LANCZOS).filter(ImageFilter.GaussianBlur(3))).astype(float)
    lum_b = 0.299 * big[..., 0] + 0.587 * big[..., 1] + 0.114 * big[..., 2]
    sat_b = big.max(axis=2) - big.min(axis=2)

    # background = bright, unsaturated, connected to the border
    bg_like = (lum_b > 200) & (sat_b < 40)
    bg = np.zeros_like(bg_like)
    q = deque()
    for i in range(S):
        for (y, x) in ((i, 0), (i, S - 1), (0, i), (S - 1, i)):
            if bg_like[y, x] and not bg[y, x]:
                bg[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < S and 0 <= nx < S and bg_like[ny, nx] and not bg[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))
    fg_b = ~bg
    blocks = fg_b.reshape(grid, 8, grid, 8)
    cover = blocks.mean(axis=(1, 3))
    fg = cover > 0.5
    # mean luminance of subject pixels only, so edges don't pick up the white wall
    lsum = (lum_b * fg_b).reshape(grid, 8, grid, 8).sum(axis=(1, 3))
    lum = lsum / np.maximum(blocks.sum(axis=(1, 3)), 1)

    # equalise luminance inside the subject, then map to 6 levels
    vals = np.sort(lum[fg])
    rank = np.searchsorted(vals, lum, side="right") / len(vals)
    norm = np.clip(rank, 0, 1) ** 1.15
    cells = []
    for y in range(grid):
        for x in range(grid):
            if fg[y, x]:
                lvl = int(round(norm[y, x] * 5))
                cells.append((x, y, lvl))
    return grid, cells


# ------------------------------------------------------------------- hero ---
def build_hero(theme_name, grid, cells, seed=7):
    t = THEMES[theme_name]
    rnd = random.Random(seed)
    W, H = 900, 360
    out = []
    a = out.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
      f'role="img" aria-label="Rijul Bhardwaj, {ROLE}. Animated pixel portrait and name.">')
    a("<title>Rijul Bhardwaj</title>")
    a("<style>")
    a(f"""
.f,.n,.e,.typ,.cur,.lab,.fade{{transform-box:fill-box;transform-origin:center}}
.f{{animation:fly 1.1s cubic-bezier(.2,1.35,.35,1) both}}
@keyframes fly{{from{{opacity:0;transform:translate(var(--x),var(--y)) scale(.1) rotate(var(--r))}}60%{{opacity:1}}to{{opacity:1;transform:none}}}}
.e{{animation:pop .5s ease-out both}}
@keyframes pop{{from{{opacity:0;transform:scale(.2)}}to{{opacity:1;transform:none}}}}
.n{{animation:lit .55s ease-out both}}
@keyframes lit{{0%{{fill:{t['empty']};transform:scale(.4)}}45%{{fill:{t['reds'][5]};transform:scale(1.35)}}100%{{transform:none}}}}
.tw{{animation:lit .55s ease-out both,tw 4.8s ease-in-out infinite}}
@keyframes tw{{0%,88%,100%{{opacity:1}}94%{{opacity:.35}}}}
.fade{{animation:fade .8s ease-out both}}
@keyframes fade{{from{{opacity:0;transform:translateY(6px)}}to{{opacity:1;transform:none}}}}
.typ{{animation:type 1.6s steps({len(ROLE)}) 3.9s both}}
@keyframes type{{from{{width:0}}to{{width:{len(ROLE) * 11.4:.0f}px}}}}
.cur{{animation:blink 1s steps(1) infinite}}
@keyframes blink{{50%{{opacity:0}}}}
.scan{{animation:scan 5s linear 3s infinite both}}
@keyframes scan{{0%{{transform:translateY(-30px);opacity:0}}10%{{opacity:.55}}60%{{opacity:.55}}70%,100%{{transform:translateY(300px);opacity:0}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
""")
    a("</style>")
    a(f'<rect width="{W}" height="{H}" rx="12" fill="{t["bg"]}"/>')

    # ---- left panel: portrait
    px, py, pw = 20, 20, 320
    a(f'<rect x="{px}.5" y="{py}.5" width="{pw}" height="{pw}" rx="10" fill="{t["panel"]}" stroke="{t["stroke"]}"/>')
    a(f'<rect class="fade" x="{px + 16}" y="{py + 14}" width="8" height="8" rx="1.5" fill="{t["accent"]}"/>')
    a(f'<text class="fade" x="{px + 30}" y="{py + 22}" font-family="{MONO}" font-size="12" '
      f'font-weight="700" fill="{t["text"]}">whoami <tspan fill="{t["muted"]}" font-weight="400">'
      f'--pixels</tspan></text>')
    cell = 5
    ox = px + (pw - grid * cell) // 2
    oy = py + 36
    a(f'<clipPath id="pc"><rect x="{ox}" y="{oy}" width="{grid * cell}" height="{grid * cell}"/></clipPath>')
    a("<g>")
    cx, cy = grid / 2, grid / 2
    for (x, y, lvl) in cells:
        d = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 / grid
        delay = 0.25 + rnd.random() * 1.1 + d * 0.9
        dx = rnd.randint(-260, 260)
        dy = rnd.randint(-200, 220)
        r = rnd.randint(-120, 120)
        a(f'<rect class="f" x="{ox + x * cell}" y="{oy + y * cell}" width="4.2" height="4.2" rx=".8" '
          f'fill="{t["reds"][5 - lvl if t["invert_portrait"] else lvl]}" style="--x:{dx}px;--y:{dy}px;--r:{r}deg;animation-delay:{delay:.2f}s"/>')
    a("</g>")
    # scan line sweeping the portrait after it assembles
    a(f'<g clip-path="url(#pc)"><rect class="scan" x="{ox}" y="{oy}" width="{grid * cell}" height="3" '
      f'fill="{t["reds"][5]}" opacity="0"/></g>')

    # ---- right panel: name in contribution squares
    rx0 = px + pw + 20
    rw = W - rx0 - 20
    a(f'<rect x="{rx0}.5" y="{py}.5" width="{rw}" height="{pw}" rx="10" fill="{t["panel"]}" stroke="{t["stroke"]}"/>')
    a(f'<rect class="fade" x="{rx0 + 16}" y="{py + 14}" width="8" height="8" rx="1.5" fill="{t["accent"]}"/>')
    a(f'<text class="fade" x="{rx0 + 30}" y="{py + 22}" font-family="{MONO}" font-size="12" '
      f'font-weight="700" fill="{t["text"]}">contributions <tspan fill="{t["muted"]}" font-weight="400">'
      f'git log --author=rijul</tspan></text>')
    cols, rows = 48, 17
    c = 10
    gx = rx0 + (rw - cols * c) // 2
    gy = py + 40
    lit = {}
    for li, word in enumerate(NAME_LINES):
        col0 = 1
        row0 = 1 + li * 8
        for ci, ch in enumerate(word):
            glyph = FONT[ch]
            for ry, line in enumerate(glyph):
                for rx_, bit in enumerate(line):
                    if bit == "1":
                        lit[(col0 + ci * 6 + rx_, row0 + ry)] = True
    for col in range(cols):
        for row in range(rows):
            x = gx + col * c
            y = gy + row * c
            if (col, row) in lit:
                lvl = rnd.choice([4, 4, 5]) if theme_name == "light" else rnd.choice([3, 4, 4, 5])
                delay = 1.7 + col * 0.045 + row * 0.012 + rnd.random() * 0.08
                cls = "n tw" if rnd.random() < 0.18 else "n"
                tw = f";animation-delay:{delay:.2f}s,{delay + rnd.random() * 4:.2f}s" if "tw" in cls else f";animation-delay:{delay:.2f}s"
                a(f'<rect class="{cls}" x="{x}" y="{y}" width="8" height="8" rx="2" fill="{t["reds"][lvl]}" style="{tw[1:]}"/>')
            else:
                # empty contribution squares, a few with faint activity
                roll = rnd.random()
                fill = t["empty"] if roll > 0.06 else t["faint"]
                delay = 0.15 + col * 0.018 + rnd.random() * 0.25
                a(f'<rect class="e" x="{x}" y="{y}" width="8" height="8" rx="2" fill="{fill}" '
                  f'style="animation-delay:{delay:.2f}s"/>')
    # role line with typing effect
    ty = gy + rows * c + 30
    a(f'<clipPath id="tc"><rect class="typ" x="{gx}" y="{ty - 18}" width="{len(ROLE) * 11.4:.0f}" height="26"/></clipPath>')
    a(f'<text x="{gx}" y="{ty}" font-family="{MONO}" font-size="19" font-weight="700" fill="{t["text"]}" '
      f'clip-path="url(#tc)">{esc(ROLE)}</text>')
    a(f'<rect class="cur" x="{gx + len(ROLE) * 11.4 + 4:.0f}" y="{ty - 16}" width="10" height="20" fill="{t["accent"]}"/>')
    a(f'<text class="fade" style="animation-delay:5.6s" x="{gx}" y="{ty + 26}" font-family="{MONO}" '
      f'font-size="12.5" fill="{t["muted"]}">{esc(TAGLINE)}</text>')
    a("</svg>")
    return "\n".join(out)


# ------------------------------------------------------------------ about ---
def build_about(theme_name, seed=11):
    t = THEMES[theme_name]
    rnd = random.Random(seed)
    W = 900
    line_h = 30
    H = 70 + line_h * len(COMMITS) + 20
    out = []
    a = out.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
      f'role="img" aria-label="About Rijul, written as a git log.">')
    a("<title>About Rijul Bhardwaj</title>")
    a("<style>")
    a(f"""
.ln{{animation:in .6s ease-out both}}
@keyframes in{{from{{opacity:0;transform:translateX(-14px)}}to{{opacity:1;transform:none}}}}
.dot{{transform-box:fill-box;transform-origin:center;animation:pop .45s cubic-bezier(.2,1.6,.4,1) both}}
@keyframes pop{{from{{transform:scale(0)}}to{{transform:none}}}}
.rail{{animation:grow 2.6s ease-out .2s both}}
@keyframes grow{{from{{stroke-dashoffset:var(--len)}}to{{stroke-dashoffset:0}}}}
.head{{animation:pulse 2.4s ease-in-out 3s infinite}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:.45}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
""")
    a("</style>")
    a(f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="10" fill="{t["panel"]}" stroke="{t["stroke"]}"/>')
    a(f'<rect x="20" y="20" width="8" height="8" rx="1.5" fill="{t["accent"]}"/>')
    a(f'<text x="34" y="28" font-family="{MONO}" font-size="12" font-weight="700" fill="{t["text"]}">about '
      f'<tspan fill="{t["muted"]}" font-weight="400">git log --graph --oneline</tspan></text>')
    x0, y0 = 36, 62
    rail_len = line_h * (len(COMMITS) - 1)
    a(f'<line class="rail" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + rail_len}" stroke="{t["reds"][2]}" '
      f'stroke-width="2" stroke-dasharray="{rail_len}" style="--len:{rail_len}"/>')
    for i, (ref, msg) in enumerate(COMMITS):
        y = y0 + i * line_h
        delay = 0.3 + i * 0.42
        sha = "".join(rnd.choice("0123456789abcdef") for _ in range(7))
        if i == 0:
            a(f'<rect class="dot" style="animation-delay:{delay:.2f}s" x="{x0 - 6}" y="{y - 6}" width="12" height="12" '
              f'rx="2.5" fill="{t["panel"]}" stroke="{t["accent"]}" stroke-width="2.5"/>')
        else:
            a(f'<rect class="dot" style="animation-delay:{delay:.2f}s" x="{x0 - 5}" y="{y - 5}" width="10" height="10" '
              f'rx="2" fill="{t["reds"][4 - min(i, 3)]}"/>')
        ref_t = (f'<tspan class="head" fill="{t["accent"]}" font-weight="700">({esc(ref)}) </tspan>' if ref else "")
        a(f'<text class="ln" style="animation-delay:{delay + 0.08:.2f}s" x="{x0 + 22}" y="{y + 4.5}" '
          f'font-family="{MONO}" font-size="13.5" fill="{t["text"]}"><tspan fill="{t["muted"]}">{sha}</tspan> '
          f'{ref_t}{esc(msg)}</text>')
    a("</svg>")
    return "\n".join(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    with_about = "--about" in sys.argv[1:]
    photo, outdir = Path(args[0]), Path(args[1])
    outdir.mkdir(parents=True, exist_ok=True)
    grid, cells = portrait_cells(photo)
    for theme in THEMES:
        (outdir / f"intro-hero-{theme}.svg").write_text(build_hero(theme, grid, cells))
        if with_about:
            (outdir / f"intro-about-{theme}.svg").write_text(build_about(theme))
    print(f"portrait: {len(cells)} squares on a {grid}x{grid} grid")
    for f in sorted(outdir.glob("intro-*.svg")):
        print(f"{f.name}: {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
