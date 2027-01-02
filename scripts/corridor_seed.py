"""Write corridor rectangles (step 1 of the two-step drafting) into the correction tool's format, for review.

    python scripts/corridor_seed.py --folder hitl/corridors --rects rects.json [--no-snap]

rects.json: {"<plan>": [[x0, y0, x1, y1], ...]} in image pixels. Each rectangle becomes a room of type "hallway" in
<folder>/annotations/<plan>.edit.json (status "draft"); touching rectangles are joined by an open connection at the
middle of where they meet. Unless --no-snap, each edge moves to the strongest wall line within 14 px (a row or column
of dark pixels along the edge), since hand-read coordinates are only good to about 10 px; edges with no wall nearby
(open corridor ends) stay. An existing edit.json whose status isn't "draft" (someone edited it) is left alone.
Open the result with:  .venv/bin/python tools/annotator/serve.py --folder hitl/corridors --types hallway
"""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image
from shapely.geometry import box
from shapely.ops import nearest_points

SNAP = 14
DARK = 150


def snap(rect, dark):
    H, W = dark.shape
    x0, y0, x1, y1 = rect

    def best_row(y, xa, xb):
        span = max(1, xb - xa)
        cands = [(dark[yy, xa:xb].sum(), -abs(yy - y), yy) for yy in range(max(0, y - SNAP), min(H, y + SNAP + 1))]
        s, _, yy = max(cands)
        return yy if s >= 0.35 * span else y

    def best_col(x, ya, yb):
        span = max(1, yb - ya)
        cands = [(dark[ya:yb, xx].sum(), -abs(xx - x), xx) for xx in range(max(0, x - SNAP), min(W, x + SNAP + 1))]
        s, _, xx = max(cands)
        return xx if s >= 0.35 * span else x

    # test only the middle 60% of each edge, so doors and crossing walls near the corners matter less
    def inner(a, b):
        m = (b - a) * 0.2
        return int(a + m), int(b - m)

    nx0 = best_col(x0, *inner(y0, y1))
    nx1 = best_col(x1, *inner(y0, y1))
    ny0 = best_row(y0, *inner(x0, x1))
    ny1 = best_row(y1, *inner(x0, x1))
    return [nx0, ny0, nx1, ny1] if nx1 > nx0 and ny1 > ny0 else rect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--rects", required=True)
    ap.add_argument("--no-snap", action="store_true")
    a = ap.parse_args()
    R = json.load(open(a.rects))
    ann = os.path.join(a.folder, "annotations")
    os.makedirs(ann, exist_ok=True)
    for plan, rects in R.items():
        p = os.path.join(ann, f"{plan}.edit.json")
        if os.path.exists(p) and json.load(open(p)).get("status") not in (None, "draft"):
            print(f"{plan}: already edited, left alone")
            continue
        im = Image.open(os.path.join(a.folder, f"{plan}.png")).convert("L")
        W, H = im.size
        dark = (np.asarray(im) < DARK).astype(np.int32)
        rs = [r if a.no_snap else snap([int(v) for v in r], dark) for r in rects]
        rooms = [{"uid": f"c{k + 1}", "type": "hallway",
                  "polygon": [[round(x / W * 1000, 1), round(y / H * 1000, 1)] for x, y in ((r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3]))]}
                 for k, r in enumerate(rs)]
        conns = []
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                A, B = box(*rs[i]), box(*rs[j])
                if A.distance(B) <= 0.01 * max(W, H):
                    pa, pb = nearest_points(A, B)
                    inter = A.buffer(0.01 * max(W, H)).intersection(B)
                    c = inter.centroid if not inter.is_empty else None
                    x, y = (c.x, c.y) if c else ((pa.x + pb.x) / 2, (pa.y + pb.y) / 2)
                    conns.append({"a": f"c{i + 1}", "b": f"c{j + 1}", "kind": "open", "pos": [round(x / W * 1000, 1), round(y / H * 1000, 1)]})
        ed = {"rooms": rooms, "connections": conns, "status": "draft", "notes": "corridor rectangles, drafted by hand-read coordinates; check and adjust",
              "source": "corridor_seed", "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(ed, open(p, "w"), indent=1)
        moved = sum(1 for r0, r1 in zip(rects, rs) if [int(v) for v in r0] != r1)
        print(f"{plan}: {len(rs)} corridor rectangles ({moved} snapped), {len(conns)} joins")


if __name__ == "__main__":
    main()
