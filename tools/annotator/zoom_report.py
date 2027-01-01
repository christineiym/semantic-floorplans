"""Score the zoom/crop test: how good is the model's draft at each grid size?

    .venv/bin/python tools/annotator/zoom_report.py            # every plan under hitl/zoom_test
    .venv/bin/python tools/annotator/zoom_report.py --root hitl/zoom_test --plans school_a

Needs, per plan:
  * drafts for every tile (draft.py on each <plan>/<grid>/ folder), and
  * ONE correction of the whole plan: correct <plan>/1x1/<plan>__1x1.png in serve.py (status need not be done).

That single correction is the reference for every tile. It is clipped to each tile's box:
  * a room with at least half its area inside the tile is kept, cut to the tile edge;
  * the visible part of any other room is "don't care": an answer room lying mostly on such a part is ignored,
    neither credited nor counted as extra;
  * a connection is kept if both rooms are kept and its doorway marker is inside the tile;
  * connections to the outside are left out on both sides, because a tile's edge is not the building's outside
    and the model can't tell the two apart.
Each tile's draft is then graded against its clipped reference with the benchmark grader (region grade first, then
one-to-one). A tile with no expected room and no answer room isn't scored. "Whole plan" columns combine the tiles:
a reference room counts as found if at least one tile credits it; rooms not half inside any tile are counted
separately ("rooms_never_whole": the tiles are too small for them).

Writes <root>/zoom_scores.csv (one row per tile) and <root>/zoom_summary.csv (one row per plan and grid), and prints
the summary.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from convert import EXTERIOR, strip_json, to_task  # noqa: E402
from floorgraph.grader import grade_pair, validate_task  # noqa: E402
from floorgraph.regions import grade_regions  # noqa: E402

KEEP = 0.5  # share of a room's area that must be inside a tile for the room to be expected there
COLS = ["region_f1", "region_type_acc", "region_edge_f1", "room_f1", "room_miou", "type_acc", "edge_f1"]


def _largest(geom):
    if geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
    return max(polys, key=lambda g: g.area) if polys else None


def clip_reference(ed, W, H, tile_box):
    """Reference (editable format, 0..1000 of the whole plan) -> (task for the tile, don't-care polygons in tile 0..1000)."""
    x0, y0, x1, y1 = tile_box
    tw, th = x1 - x0, y1 - y0
    T = box(x0, y0, x1, y1)
    to_tile = lambda x, y: [(x - x0) / tw * 1000, (y - y0) / th * 1000]  # noqa: E731
    rooms, kept, dont_care = [], set(), []
    for r in ed.get("rooms", []):
        pts = [(p[0] / 1000 * W, p[1] / 1000 * H) for p in r.get("polygon", [])]
        if len(pts) < 3:
            continue
        P = Polygon(pts).buffer(0)
        if P.area <= 0:
            continue
        inside = P.intersection(T)
        piece = _largest(inside)
        if piece is None or piece.area <= 0:
            continue
        poly = [to_tile(x, y) for x, y in list(piece.exterior.coords)[:-1]]
        if inside.area >= KEEP * P.area:
            rooms.append({"uid": r["uid"], "type": r.get("type"), "polygon": poly})
            kept.add(r["uid"])
        else:
            dont_care.append(Polygon(poly))
    conns = []
    for c in ed.get("connections", []):
        if c.get("b") == EXTERIOR or c.get("a") not in kept or c.get("b") not in kept:
            continue
        pos = c.get("pos")
        if pos is not None:
            px, py = pos[0] / 1000 * W, pos[1] / 1000 * H
            if not T.contains(Point(px, py)):
                continue
            pos = to_tile(px, py)
        conns.append({"a": c["a"], "b": c["b"], "kind": c.get("kind", "door"), "pos": pos})
    task, _ = to_task({"rooms": rooms, "connections": conns}, tw, th, renumber=False)
    return task, dont_care


def strip_exterior(task):
    for r in task["rooms"]:
        for s in r.get("sides", []):
            s["links"] = [l for l in s.get("links", []) if l.lstrip("|") != EXTERIOR]
    return task


def drop_dont_care(pred, dont_care):
    """Remove answer rooms lying mostly on don't-care parts, and links to them."""
    if not dont_care:
        return pred, 0
    U = unary_union([d.buffer(0) for d in dont_care])
    gone = set()
    for r in pred["rooms"]:
        try:
            P = Polygon(r["polygon"]).buffer(0)
        except Exception:
            continue
        if P.area > 0 and P.intersection(U).area >= 0.5 * P.area:
            gone.add(r["id"])
    rooms = [r for r in pred["rooms"] if r["id"] not in gone]
    for r in rooms:
        for s in r.get("sides", []):
            s["links"] = [l for l in s.get("links", []) if l.lstrip("|") not in gone]
    return {"rooms": rooms}, len(gone)


def score_tile(ref_ed, W, H, tile, ann_dir):
    stem = os.path.splitext(tile["image"])[0]
    gt, dont_care = clip_reference(ref_ed, W, H, tile["box"])
    gt = strip_exterior(gt)
    row = {"image": tile["image"], "zoom": tile["zoom"], "n_ref_rooms": len(gt["rooms"]), "has_draft": False}
    expected = {r["id"] for r in gt["rooms"]}
    dp = os.path.join(ann_dir, stem + ".draft.json")
    if not os.path.exists(dp):
        return row, set(), expected
    d = json.load(open(dp))
    task = d.get("task") or (strip_json(d.get("raw", "")) if d.get("finish_reason") != "length" else None) or {"rooms": []}
    pred, _ = validate_task(task)
    pred, n_ignored = drop_dont_care(strip_exterior(pred), dont_care)
    m = grade_pair(pred, gt)
    rm, det = grade_regions(pred, gt, explain=True)
    row.update(has_draft=True, cut_off=d.get("finish_reason") == "length", seconds=d.get("seconds"),
               tokens=d.get("generation_tokens"), n_pred_rooms=len(pred["rooms"]), n_ignored=n_ignored,
               **{k: rm[k] for k in COLS if k in rm}, **{k: m[k] for k in COLS if k in m})
    # counts, for pooling over tiles
    gtype = {r["id"]: r.get("type") for r in gt["rooms"]}
    tf = det.get("types_for_gt", {})
    known = [g for g in tf if gtype.get(g) not in (None, "unknown")]
    row.update(n_type_known=len(known), n_type_ok=sum(gtype[g] in tf[g] for g in known),
               **{k: rm[k] for k in ("n_gt_credited", "n_pred_credited", "n_region_gt_edges", "n_region_pred_edges",
                                     "n_region_edge_tp") if k in rm},
               **{k: m[k] for k in ("n_gt_edges", "n_pred_edges", "n_edge_tp") if k in m})
    if not gt["rooms"] and not pred["rooms"]:  # nothing expected, nothing drawn: not scored
        row.update({k: np.nan for k in COLS})
    return row, set(det["credited_gt"]), expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "hitl", "zoom_test"))
    ap.add_argument("--plans", default="", help="comma-separated plan names (default: all)")
    a = ap.parse_args()
    plans = a.plans.split(",") if a.plans else sorted(p for p in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, p)))
    rows, summary = [], []
    for plan in plans:
        pdir = os.path.join(a.root, plan)
        ref_p = os.path.join(pdir, "1x1", "annotations", f"{plan}__1x1.edit.json")
        if not os.path.exists(ref_p):
            print(f"{plan}: no correction of the whole plan yet ({os.path.relpath(ref_p, ROOT)}); skipped")
            continue
        ref = json.load(open(ref_p))
        all_ref = {r["uid"] for r in ref.get("rooms", []) if len(r.get("polygon", [])) >= 3}
        for grid in sorted(g for g in os.listdir(pdir) if os.path.exists(os.path.join(pdir, g, "tiles.json"))):
            gdir = os.path.join(pdir, grid)
            entry = next(e for e in json.load(open(os.path.join(gdir, "tiles.json"))) if e["plan"] == plan and e["grid"] == grid)
            W, H = entry["source_size"]
            found, expected, tile_rows = set(), set(), []
            for t in entry["tiles"]:
                r, credited, exp = score_tile(ref, W, H, t, os.path.join(gdir, "annotations"))
                found |= credited
                expected |= exp
                tile_rows.append({"plan": plan, "grid": grid, **r})
            rows += tile_rows
            df = pd.DataFrame(tile_rows)
            done = df[df.has_draft]
            s = {"plan": plan, "grid": grid, "tiles": len(df), "drafted": len(done),
                 "zoom": df.zoom.max(), "ref_rooms": len(all_ref),
                 "rooms_never_whole": len(all_ref - expected),
                 "rooms_found_whole_plan": round(len(found & expected) / max(len(expected), 1), 3)}
            if len(done):
                s.update(cut_off=int(done.cut_off.sum()), minutes=round(done.seconds.sum() / 60, 1),
                         **{k: round(float(np.nanmean(done[k])), 3) if done[k].notna().any() else None for k in COLS})
            summary.append(s)
    if not summary:
        raise SystemExit("nothing to score yet")
    pd.DataFrame(rows).to_csv(os.path.join(a.root, "zoom_scores.csv"), index=False)
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(a.root, "zoom_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False))
    print("\nregion_* = region grade (primary); room_f1/room_miou/type_acc/edge_f1 = one-to-one; means over tiles."
          "\nrooms_found_whole_plan = share of the plan's rooms credited in at least one tile (of those at least half inside"
          "\n  some tile); rooms_never_whole = rooms not half inside any tile: the tiles are too small for them.")


if __name__ == "__main__":
    main()
