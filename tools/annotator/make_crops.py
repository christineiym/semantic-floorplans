"""Cut plan images into overlapping tiles, for the zoom/crop test or for an annotation set.

Zoom test (one folder per plan and grid, each usable by draft.py and serve.py):
    .venv/bin/python tools/annotator/make_crops.py hitl/originals/school_a.png --grids 1x1,2x2,3x3
    -> hitl/zoom_test/school_a/1x1/school_a__1x1.png
       hitl/zoom_test/school_a/2x2/school_a__2x2_r1c1.png ... r2c2.png
       hitl/zoom_test/school_a/<grid>/tiles.json   (where each tile sits in the original)

Annotation set (all tiles of all plans in one flat folder):
    .venv/bin/python tools/annotator/make_crops.py hitl/originals/*.png --grids 2x2 --into hitl/pilot

Grid RxC = R rows, C columns. Neighbouring tiles overlap by --overlap (a fraction of the tile size), so a room cut by
one tile's edge is whole, or nearly, in the next. Tiles are saved at full resolution; draft.py shrinks each to 1,024 px
on its long side, so on a large scan a smaller tile means more detail per room ("zoom" in tiles.json: detail relative
to the whole plan). draft.py never enlarges, so a tile of an image already at or under 1,024 px gets no extra detail,
only fewer rooms; --upscale enlarges such tiles to 1,024 px (grid folders then end in "up", e.g. 2x2up).
The originals are never changed.
"""
import argparse
import json
import os

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAX_SIDE = 1024  # what draft.py feeds the model


def boxes(W, H, rows, cols, overlap):
    """Tile boxes (x0, y0, x1, y1) in pixels, row by row; neighbours overlap by `overlap` of a tile."""
    def spans(L, n):
        if n == 1:
            return [(0, L)]
        t = L / (n - (n - 1) * overlap)
        step = t * (1 - overlap)
        return [(round(i * step), round(min(L, i * step + t))) for i in range(n)]
    return [(x0, y0, x1, y1) for (y0, y1) in spans(H, rows) for (x0, x1) in spans(W, cols)]


def scale(w, h):
    return min(1.0, MAX_SIDE / max(w, h))


def cut(path, grid, overlap, out_dir, upscale=False):
    plan = os.path.splitext(os.path.basename(path))[0]
    variant = grid + ("up" if upscale else "")
    rows, cols = (int(v) for v in grid.lower().split("x"))
    im = Image.open(path)
    im.load()
    W, H = im.size
    os.makedirs(out_dir, exist_ok=True)
    tiles = []
    for k, (x0, y0, x1, y1) in enumerate(boxes(W, H, rows, cols, overlap)):
        r, c = divmod(k, cols)
        name = f"{plan}__{variant}" + ("" if rows * cols == 1 else f"_r{r + 1}c{c + 1}") + ".png"
        tile = im.crop((x0, y0, x1, y1))
        if upscale and max(tile.size) < MAX_SIDE:
            f = MAX_SIDE / max(tile.size)
            tile = tile.resize((round(tile.width * f), round(tile.height * f)), Image.LANCZOS)
        tile.save(os.path.join(out_dir, name))
        # zoom: pixels per plan pixel as the model sees it, relative to the whole plan as the model sees it
        tiles.append({"image": name, "box": [x0, y0, x1, y1], "row": r + 1, "col": c + 1,
                      "zoom": round(tile.width * scale(*tile.size) / (x1 - x0) / scale(W, H), 2)})
    return {"plan": plan, "source": os.path.abspath(path), "source_size": [W, H],
            "grid": variant, "overlap": overlap, "upscaled": upscale, "tiles": tiles}


def write_index(out_dir, entries):
    """tiles.json: one entry per (plan, grid); merges with what is already there."""
    p = os.path.join(out_dir, "tiles.json")
    old = json.load(open(p)) if os.path.exists(p) else []
    keep = [e for e in old if (e["plan"], e["grid"]) not in {(n["plan"], n["grid"]) for n in entries}]
    with open(p, "w") as fh:
        json.dump(keep + entries, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", help="original plan images")
    ap.add_argument("--grids", default="1x1,2x2,3x3", help="comma-separated RxC grids")
    ap.add_argument("--overlap", type=float, default=0.15, help="overlap between neighbouring tiles (fraction of a tile)")
    ap.add_argument("--out", default=os.path.join(ROOT, "hitl", "zoom_test"), help="zoom-test root (one folder per plan/grid)")
    ap.add_argument("--upscale", action="store_true",
                    help="enlarge tiles smaller than 1,024 px to 1,024 px (true zoom on small images); grids get a 'up' suffix")
    ap.add_argument("--into", default=None, help="instead: put every tile into this one flat folder")
    a = ap.parse_args()
    if not 0 <= a.overlap < 0.5:
        raise SystemExit("--overlap must be in [0, 0.5)")
    for path in a.images:
        plan = os.path.splitext(os.path.basename(path))[0]
        if "__" in plan:
            raise SystemExit(f"{path}: plan names must not contain '__' (used to separate plan and tile)")
        for grid in a.grids.split(","):
            d = a.into or os.path.join(a.out, plan, grid + ("up" if a.upscale else ""))
            e = cut(path, grid, a.overlap, d, a.upscale)
            write_index(d, [e])
            zs = sorted({t["zoom"] for t in e["tiles"]})
            print(f"{plan} {grid}: {len(e['tiles'])} tiles -> {d} (detail x{zs[0]}–{zs[-1]} vs whole plan)")


if __name__ == "__main__":
    main()
