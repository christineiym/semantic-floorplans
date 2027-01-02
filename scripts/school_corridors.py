"""Two-step drafting for real plans: corridors from the correction tool (step 1), the trained model on the regions
between them (step 2), then stitching, room numbers and the local page.

    python scripts/school_corridors.py build    # regions + crops for every plan with corridors in hitl/corridors
    .venv-mlx/bin/python tools/annotator/draft.py --folder runs/corridors/regions
    python scripts/school_corridors.py finish   # stitch, room numbers (Tesseract), buildLang + page

Step 1 input: hitl/corridors/<plan>.png and annotations/<plan>.edit.json, whose rooms of type "hallway" are the corridor
segments (drawn or adjusted in serve.py; scripts/corridor_seed.py writes a first draft). The building footprint comes
from the image: wall lines are found, closed and filled, and the largest piece is kept. Regions and stitching:
scripts/corridor_pipeline.py. Output: reports/schools/school_plans_corridors.html and _buildlang.txt.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from corridor_pipeline import crop_regions, regions, stitch_with_corridors  # noqa: E402

CORR = os.path.join(ROOT, "hitl", "corridors")
WORK = os.path.join(ROOT, "runs", "corridors")


def footprint(path, scale=3, dark=200):
    """Building outline from the image: dark pixels, closed over small gaps, holes filled, largest piece kept."""
    im = Image.open(path).convert("L")
    W, H = im.size
    small = np.asarray(im.resize((W // scale, H // scale), Image.BILINEAR)) < dark
    closed = ndimage.binary_closing(small, structure=np.ones((5, 5)), iterations=3)
    filled = ndimage.binary_fill_holes(closed)
    lab, n = ndimage.label(filled)
    if n == 0:
        return box(0, 0, W, H)
    keep = lab == (np.argmax(ndimage.sum(filled, lab, range(1, n + 1))) + 1)
    rows = []
    for y in range(keep.shape[0]):
        xs = np.flatnonzero(np.diff(np.concatenate([[0], keep[y].astype(np.int8), [0]])))
        rows += [box(a * scale, y * scale, b * scale, (y + 1) * scale) for a, b in zip(xs[::2], xs[1::2])]
    fp = unary_union(rows).buffer(scale).buffer(-scale).simplify(scale)
    if fp.geom_type != "Polygon":
        fp = max(fp.geoms, key=lambda g: g.area)
    return Polygon(fp.exterior)


def corridors_of(plan, W, H):
    ed = json.load(open(os.path.join(CORR, "annotations", f"{plan}.edit.json")))
    out = []
    for r in ed.get("rooms", []):
        if r.get("type") != "hallway" or len(r.get("polygon", [])) < 3:
            continue
        P = Polygon([(x / 1000 * W, y / 1000 * H) for x, y in r["polygon"]]).buffer(0)
        if P.area > 0:
            out.append(P)
    return out


def plans():
    return sorted(os.path.splitext(f)[0] for f in os.listdir(CORR) if f.endswith(".png")
                  and os.path.exists(os.path.join(CORR, "annotations", os.path.splitext(f)[0] + ".edit.json")))


def build(a):
    entries, meta = [], {}
    for plan in plans():
        img = os.path.join(CORR, f"{plan}.png")
        W, H = Image.open(img).size
        cors = corridors_of(plan, W, H)
        fp = footprint(img)
        regs = regions(cors, fp, W, H, split="nearest")
        entries.append(crop_regions(img, plan, regs, os.path.join(WORK, "regions")))
        meta[plan] = {"footprint": list(fp.exterior.coords), "corridors": len(cors), "regions": len(regs)}
        print(f"{plan}: {len(cors)} corridor segments -> {len(regs)} regions")
    json.dump(entries, open(os.path.join(WORK, "regions", "tiles.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(WORK, "plans.json"), "w"), indent=1)
    print(f"{sum(len(e['tiles']) for e in entries)} region crops in runs/corridors/regions")


def finish(a):
    meta = json.load(open(os.path.join(WORK, "plans.json")))
    st = os.path.join(WORK, "stitched")
    os.makedirs(os.path.join(st, "annotations"), exist_ok=True)
    for e in json.load(open(os.path.join(WORK, "regions", "tiles.json"))):
        plan = e["plan"]
        W, H = e["source_size"]
        cors = corridors_of(plan, W, H)
        fp = Polygon(meta[plan]["footprint"])
        task, info = stitch_with_corridors(e, os.path.join(WORK, "regions", "annotations"), [(c, "hallway") for c in cors], fp)
        shutil.copy(os.path.join(CORR, f"{plan}.png"), os.path.join(st, f"{plan}.png"))
        done = [i for i in info if i["drafted"]]
        json.dump({"image": f"{plan}.png", "model": f"corridors first: {len(cors)} corridor segments (step 1) + {len(done)} of {len(info)} regions",
                   "raw": json.dumps(task), "task": task, "finish_reason": "stop", "tiles": info,
                   "generation_tokens": sum(i["tokens"] or 0 for i in done), "seconds": round(sum(i["seconds"] or 0 for i in done), 1)},
                  open(os.path.join(st, "annotations", f"{plan}.draft.json"), "w"), indent=1)
        print(f"{plan}: {len(task['rooms'])} nodes ({sum(r.get('corridor', False) for r in task['rooms'])} corridor segments)")
    py = os.path.join(ROOT, ".venv", "bin", "python")
    subprocess.run([py, os.path.join(ROOT, "scripts", "ocr_room_labels.py"), "--drafts", st, "--out", os.path.join(WORK, "labelled")], check=True)
    subprocess.run([py, os.path.join(ROOT, "scripts", "render_drafts.py"), "--folder", os.path.join(WORK, "labelled"),
                    "--out", os.path.join(ROOT, "reports", "schools"), "--title", "School plans corridors", "--sources", os.path.join(CORR, "sources.json"),
                    "--note", "Two steps. Step 1: corridor segments drawn by hand (hitl/corridors; grey-blue 'hallway' rooms). Step 2: the plan is split into "
                              "the regions between corridors, each region (with a strip of its corridor) is drafted by the trained model, and the answers are "
                              "stitched: answer rooms lying on a corridor become that corridor, rooms seen twice are kept once, touching corridors are joined "
                              "by open connections. Room numbers read with Tesseract name the rooms."], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "finish"])
    a = ap.parse_args()
    build(a) if a.cmd == "build" else finish(a)


if __name__ == "__main__":
    main()
