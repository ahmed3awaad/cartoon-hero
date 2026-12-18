"""Procedural material swatches for the Macan profile (marble, stone, wood, etc.)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
S = 900  # px, square swatches


def noise(h, w, ry, rx, seed):
    r = np.random.default_rng(seed).random((ry + 1, rx + 1)).astype(np.float32)
    return np.asarray(Image.fromarray(r, mode="F").resize((w, h), Image.BICUBIC))


def fbm(h, w, by, bx, octaves=6, pers=0.5, seed=0):
    total = np.zeros((h, w), np.float32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        total += amp * noise(h, w, int(by * 2 ** o), int(bx * 2 ** o), seed + o * 101)
        norm += amp
        amp *= pers
    return total / norm


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def mix(a, b, t):
    t = t[..., None]
    return a * (1 - t) + b * t


def blur(a, r):
    lo, hi = float(a.min()), float(a.max())
    span = (hi - lo) or 1.0
    u16 = ((a - lo) / span * 255).clip(0, 255).astype(np.uint8)
    out = np.asarray(Image.fromarray(u16, mode="L").filter(ImageFilter.GaussianBlur(r))).astype(np.float32)
    return out / 255 * span + lo


def save(rgb, name, grain=2.0, seed=0):
    g = np.random.default_rng(seed).normal(0, grain, rgb.shape[:2]).astype(np.float32)
    rgb = np.clip(rgb + g[..., None], 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(OUT / f"{name}.jpg", quality=86, optimize=True, progressive=True)


y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S


def veins(t, width, power=1.6):
    v = np.abs(np.sin(t * np.pi))
    return np.clip(1 - v / width, 0, 1) ** power


def lines(t, px, power=1.4):
    """Zero-contours of sin(pi*t) drawn at a constant width of about px pixels."""
    g = np.sin(t * np.pi)
    gy, gx = np.gradient(g)
    d = np.abs(g) / (np.hypot(gx, gy) + 1e-6)
    return np.clip(1 - d / px, 0, 1) ** power


# ---------- Carrara marble: white ground, soft grey veins ----------
def carrara():
    n1, n2, n3 = fbm(S, S, 2, 2, 4, 0.5, 1), fbm(S, S, 2, 3, 5, 0.5, 2), fbm(S, S, 2, 2, 4, 0.5, 3)
    t1 = (x * 1.0 + y * 0.55) * 2.4 + (n1 - 0.5) * 2.8
    t2 = (x * 0.25 - y * 1.0) * 4.5 + (n2 - 0.5) * 4.5
    gate1 = np.clip((n3 - 0.38) * 2.6, 0, 1)
    gate2 = np.clip((fbm(S, S, 2, 2, 4, 0.5, 4) - 0.45) * 2.4, 0, 1)
    v = lines(t1, 3.2) * gate1 + 0.55 * lines(t2, 1.6) * gate2
    halo = blur(v, 10) * 0.9
    v = np.clip(blur(v, 0.9) + halo, 0, 1)
    cloud = fbm(S, S, 2, 2, 5, 0.5, 5)
    base = mix(hexrgb("#E9E8E4"), hexrgb("#F6F5F2"), np.clip(cloud * 1.2 - 0.1, 0, 1))
    rgb = mix(base, hexrgb("#7C8188"), np.clip(v * 0.8, 0, 1))
    save(rgb, "carrara", 1.6, 11)


# ---------- Nero Marquina: near-black ground, crisp white veins ----------
def nero():
    n1, n2 = fbm(S, S, 2, 2, 4, 0.5, 21), fbm(S, S, 2, 2, 5, 0.5, 22)
    t1 = (x * 0.9 - y * 0.7) * 2.2 + (n1 - 0.5) * 3.8
    t2 = (x * 0.4 + y * 1.0) * 3.6 + (n2 - 0.5) * 4.8
    g1 = np.clip((fbm(S, S, 2, 2, 4, 0.5, 23) - 0.4) * 3, 0, 1)
    g2 = np.clip((fbm(S, S, 2, 2, 4, 0.5, 24) - 0.5) * 3, 0, 1)
    v = lines(t1, 2.6) * g1 + 0.8 * lines(t2, 1.4) * g2
    v = np.clip(blur(v, 0.6) + blur(v, 8) * 0.6, 0, 1)
    cloud = fbm(S, S, 3, 3, 5, 0.5, 25)
    base = mix(hexrgb("#121315"), hexrgb("#24262A"), cloud)
    rgb = mix(base, hexrgb("#E6E3DD"), np.clip(v, 0, 1))
    save(rgb, "nero", 1.8, 12)


# ---------- Travertine: warm beige bands with horizontal pores ----------
def travertine():
    bands = fbm(S, S, 22, 2, 5, 0.55, 31)
    fine = fbm(S, S, 90, 6, 3, 0.5, 32)
    base = mix(hexrgb("#D3C1A2"), hexrgb("#EADFCB"), np.clip(bands * 1.5 - 0.25, 0, 1))
    base = base * (0.96 + 0.08 * fine[..., None])
    lines = veins(y * 16 + (fbm(S, S, 3, 1, 4, 0.5, 34) - 0.5) * 2.5, 0.12, 2) * 0.12
    base = base * (1 - lines[..., None])
    p = fbm(S, S, 160, 40, 2, 0.45, 33)
    pits = np.clip((0.22 - p) * 22, 0, 1)
    shade = np.roll(pits, 2, axis=0)  # darker lip on top edge of each pore
    rgb = base * (1 - 0.18 * pits[..., None]) * (1 - 0.10 * np.clip(shade - pits, 0, 1)[..., None])
    rgb = mix(rgb, hexrgb("#A58F70"), pits * 0.28)
    save(rgb, "travertine", 1.8, 13)


# ---------- Natural oak boards ----------
def oak():
    rows = []
    boards = 3
    h = S // boards
    for b in range(boards):
        yy = np.mgrid[0:h, 0:S][0].astype(np.float32) / h
        gn = fbm(h, S, 4, 1, 4, 0.5, 40 + b)
        rings = yy * 5.0 + (gn - 0.5) * 3.2 + b * 0.37
        late = veins(rings, 0.22, 2.2)
        fibres = fbm(h, S, 140, 2, 2, 0.5, 50 + b)
        flecks = np.clip((fbm(h, S, 60, 10, 2, 0.5, 60 + b) - 0.7) * 6, 0, 1)
        tone = 0.94 + 0.10 * np.random.default_rng(70 + b).random()
        base = mix(hexrgb("#CFA778"), hexrgb("#9C6E42"), np.clip(late * 0.8, 0, 1)) * tone
        base = base * (0.93 + 0.12 * fibres[..., None]) * (1 + 0.05 * flecks[..., None])
        base[:2] *= 0.62  # joint shadow
        base[2:3] *= 1.06
        rows.append(base)
    rgb = np.concatenate(rows, axis=0)
    if rgb.shape[0] < S:
        rgb = np.concatenate([rgb, rgb[: S - rgb.shape[0]]], axis=0)
    save(rgb, "oak", 1.5, 14)


# ---------- Terrazzo ----------
def terrazzo():
    k = 2
    img = Image.new("RGB", (S * k, S * k), "#E8E3DA")
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(80)
    palette = ["#BEB3A3", "#8E867A", "#D8CFC1", "#6D6963", "#C8A386", "#A4AAAD", "#B9A08A", "#2F2D2B"]
    weights = np.array([18, 14, 16, 10, 10, 9, 8, 3], float)
    weights /= weights.sum()
    for _ in range(1500):
        cx, cy = rng.random(2) * S * k
        r = float(np.clip(rng.lognormal(2.0, 0.55), 2.5, 34)) * k
        n = rng.integers(5, 9)
        ang = np.sort(rng.random(n) * 2 * np.pi)
        rad = r * (0.55 + 0.45 * rng.random(n))
        stretch = 0.6 + 0.6 * rng.random()
        rot = rng.random() * np.pi
        pts = []
        for a, rr in zip(ang, rad):
            px, py = np.cos(a) * rr, np.sin(a) * rr * stretch
            pts.append((cx + px * np.cos(rot) - py * np.sin(rot), cy + px * np.sin(rot) + py * np.cos(rot)))
        d.polygon(pts, fill=palette[rng.choice(len(palette), p=weights)])
    img = img.resize((S, S), Image.LANCZOS)
    rgb = np.asarray(img).astype(np.float32)
    rgb *= (0.97 + 0.05 * fbm(S, S, 4, 4, 4, 0.5, 81))[..., None]
    save(rgb, "terrazzo", 2.2, 15)


# ---------- Microcement / polished plaster ----------
def microcement():
    c1 = fbm(S, S, 2, 3, 6, 0.55, 90)
    sweep = np.sin(((x * 0.8 + y * 0.6) * 9 + (fbm(S, S, 2, 2, 4, 0.5, 91) - 0.5) * 6) * np.pi)
    sweep = blur(sweep, 6)
    speck = fbm(S, S, 200, 200, 1, 0.5, 92)
    base = mix(hexrgb("#BDB7AD"), hexrgb("#D6D1C8"), np.clip(c1 * 1.4 - 0.2, 0, 1))
    rgb = base * (1 + 0.025 * sweep[..., None]) * (0.985 + 0.03 * speck[..., None])
    save(rgb, "microcement", 2.4, 16)


# ---------- Brushed brass ----------
def brass():
    streak = fbm(S, S, 320, 2, 3, 0.6, 100)
    streak2 = fbm(S, S, 900, 4, 1, 0.5, 101)
    sheen = 0.5 + 0.5 * np.cos((y - 0.32) * np.pi * 1.35)
    t = np.clip(sheen * 0.85 + (streak - 0.5) * 0.35 + (streak2 - 0.5) * 0.18, 0, 1)
    lo, mid, hi = hexrgb("#6F5124"), hexrgb("#B28C47"), hexrgb("#EBD196")
    rgb = np.where(t[..., None] < 0.55, mix(lo, mid, t / 0.55), mix(mid, hi, (t - 0.55) / 0.45))
    save(rgb, "brass", 1.2, 17)


for f in (carrara, nero, travertine, oak, terrazzo, microcement, brass):
    f()
    print("made", f.__name__)
