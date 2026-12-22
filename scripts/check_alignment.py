"""Measure SVG/PNG alignment for every sample. The annotated wall outlines are drawn at the
image's scale and slid over the ink (non-white pixels) of F1_scaled.png by up to +-`shift` px.
An aligned annotation matches the ink best at zero offset; a shifted one peaks elsewhere, and a
scaled or unrelated one has no clear peak. Outlines, not filled walls, so that plans drawing
walls as hollow outlines score the same as plans with solid walls.

Columns: ink0 (share of outline pixels on ink at zero offset), ink_best (best over offsets),
best_dx/best_dy (offset of the best match, px at 1024 max side), peak_ratio = ink0 / ink_best.

    python scripts/check_alignment.py --root data/cubicasa5k --out data/alignment.csv
"""
import argparse, os, warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from xml.dom import minidom

from floorgraph.cubicasa import _polygon_of

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None


def wall_ink(folder, max_side=1024, white=200, shift=24, step=2):
    with Image.open(os.path.join(folder, "F1_scaled.png")) as im:
        W, H = im.size
        s = max_side / max(W, H)
        g = np.asarray(im.convert("L").resize((max(1, round(W * s)), max(1, round(H * s))), Image.BILINEAR))
    pad = shift + 2
    mask = Image.new("L", (g.shape[1] + 2 * pad, g.shape[0] + 2 * pad), 0)  # walls beyond this are clipped
    dr = ImageDraw.Draw(mask)
    n = 0
    for el in minidom.parse(os.path.join(folder, "model.svg")).getElementsByTagName("g"):
        if el.getAttribute("id") == "Wall":
            p = _polygon_of(el)
            if p is not None:
                dr.line([(x * s + pad, y * s + pad) for x, y in p.exterior.coords], fill=255, width=2)
                n += 1
    m = np.asarray(mask) > 0
    if not n or not m.any():
        return {}
    ink = np.zeros_like(m)
    ink[pad:pad + g.shape[0], pad:pad + g.shape[1]] = g < white
    ys, xs = np.nonzero(m)
    best, best_d = -1.0, (0, 0)
    scores = {}
    Hm, Wm = ink.shape
    for dy in range(-shift, shift + 1, step):
        for dx in range(-shift, shift + 1, step):
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < Hm) & (xx >= 0) & (xx < Wm)  # outline pixels off the image count as no ink
            v = float(ink[yy[ok], xx[ok]].sum() / len(ys))
            scores[(dx, dy)] = v
            if v > best:
                best, best_d = v, (dx, dy)
    ink0 = scores[(0, 0)]
    return {"ink0": ink0, "ink_best": best, "best_dx": best_d[0], "best_dy": best_d[1],
            "peak_ratio": ink0 / best if best > 0 else float("nan")}


def job(a):
    root, split, rel = a
    try:
        r = wall_ink(os.path.join(root, rel.strip("/")))
    except Exception as e:  # noqa: BLE001
        r = {"error": f"{type(e).__name__}: {e}"}
    return {"split": split, "sample": rel, **r}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default="data/alignment.csv")
    a = ap.parse_args()
    jobs = []
    for split in ("train", "val", "test"):
        with open(os.path.join(a.root, f"{split}.txt")) as fh:
            jobs += [(a.root, split, l.strip()) for l in fh.read().splitlines() if l.strip()]
    with Pool() as p:
        df = pd.DataFrame(p.map(job, jobs, chunksize=8))
    df.to_csv(a.out, index=False)
    off = np.hypot(df.best_dx, df.best_dy)
    print(df.peak_ratio.describe().round(3))
    print("best offset (px at 1024):", pd.cut(off, [-1, 0, 3, 6, 12, 24, 40]).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
