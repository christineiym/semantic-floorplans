"""Stitch tile drafts (make_crops.py tiles + draft.py answers) back into one draft per plan.

    python scripts/stitch_tiles.py --tiles runs/schools/tiles_2x2 --plans runs/schools/whole --out runs/schools/stitched

For each plan:
  * every tile answer's rooms are mapped back to plan coordinates (tiles.json gives each tile's box);
  * a room seen in two overlapping tiles is merged: if 60% or more of the smaller outline lies inside the larger, they are one
    room, and the larger outline and its type are kept;
  * connections are carried over from every tile, placed at the middle of the wall that carried them, and the sides,
    directions and order are rebuilt from the geometry (tools/annotator/convert.py, the same code as the ground truth);
  * a link to the outside is kept only if its wall lies near the plan's edge (within 4% of the plan size): a tile's
    cut edge is not the building's outside.
Writes <out>/<plan>.png (a copy of the plan) and <out>/annotations/<plan>.draft.json, so scripts/render_drafts.py and the
correction tool (serve.py) can read it. Connections that cross a cut line are only found if both rooms show up in one tile.
"""
import argparse
import json
import math
import os
import shutil
import sys
from collections import defaultdict

from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
from convert import EXTERIOR, strip_json, to_task  # noqa: E402
from floorgraph.grader import validate_task  # noqa: E402

COVER = 0.6
EDGE = 0.04


def tile_task(ann, tile):
    p = os.path.join(ann, os.path.splitext(tile["image"])[0] + ".draft.json")
    if not os.path.exists(p):
        return None, None
    d = json.load(open(p))
    task = d.get("task") or (strip_json(d.get("raw", "")) if d.get("finish_reason") != "length" else None) or {"rooms": []}
    return validate_task(task)[0], d


def stitch(entry, ann):
    W, H = entry["source_size"]
    rooms, conns, info = [], [], []  # rooms: {uid, type, polygon (plan px), P}
    for t in entry["tiles"]:
        task, d = tile_task(ann, t)
        info.append({"tile": t["image"], "drafted": d is not None, "cut_off": bool(d and d.get("finish_reason") == "length"),
                     "rooms": len(task["rooms"]) if task else 0, "tokens": d.get("generation_tokens") if d else None,
                     "seconds": d.get("seconds") if d else None})
        if not task:
            continue
        x0, y0, x1, y1 = t["box"]
        to_px = lambda p: (x0 + p[0] / 1000 * (x1 - x0), y0 + p[1] / 1000 * (y1 - y0))  # noqa: E731
        local = {}
        for r in task["rooms"]:
            pts = [to_px(p) for p in r["polygon"]]
            P = Polygon(pts).buffer(0)
            if P.area <= 0:
                continue
            uid = None
            for o in rooms:
                if o["tile"] == t["image"]:
                    continue
                inter = P.intersection(o["P"]).area
                if inter >= COVER * min(P.area, o["P"].area):
                    uid = o["uid"]
                    if P.area > o["P"].area:  # keep the fuller outline
                        o.update(polygon=pts, P=P, type=r.get("type"), tile=t["image"])
                    break
            if uid is None:
                uid = f"u{len(rooms) + 1}"
                rooms.append({"uid": uid, "type": r.get("type"), "polygon": pts, "P": P, "tile": t["image"]})
            local[r["id"]] = (uid, pts)
        for r in task["rooms"]:
            if r["id"] not in local:
                continue
            uid, pts = local[r["id"]]
            for si, s in enumerate(r.get("sides", [])):
                a, b = pts[si % len(pts)], pts[(si + 1) % len(pts)]
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                for l in s.get("links", []):
                    kind = "open" if str(l).startswith("|") else "door"
                    tgt = str(l).lstrip("|")
                    if tgt == EXTERIOR:
                        near = min(mid[0] / W, (W - mid[0]) / W, mid[1] / H, (H - mid[1]) / H) <= EDGE
                        if near:
                            conns.append((uid, EXTERIOR, kind, mid))
                    elif tgt in local and local[tgt][0] != uid:
                        conns.append((uid, local[tgt][0], kind, mid))
    # one connection per pair (doors win over open; first position kept)
    best = {}
    for a, b, kind, mid in conns:
        key = (a, b) if b == EXTERIOR else tuple(sorted((a, b)))
        if key not in best or (kind == "door" and best[key][2] == "open"):
            best[key] = (a, b, kind, mid)
    ed = {"rooms": [{"uid": r["uid"], "type": r["type"], "polygon": [[x / W * 1000, y / H * 1000] for x, y in r["polygon"]]} for r in rooms],
          "connections": [{"a": a, "b": b, "kind": k, "pos": [m[0] / W * 1000, m[1] / H * 1000]} for a, b, k, m in best.values()]}
    task, warnings = to_task(ed, W, H)
    return task, info, warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True, help="folder with tiles, tiles.json and annotations/ (drafts)")
    ap.add_argument("--plans", required=True, help="folder with the whole plan images")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "annotations"), exist_ok=True)
    for entry in json.load(open(os.path.join(a.tiles, "tiles.json"))):
        plan = entry["plan"]
        task, info, warnings = stitch(entry, os.path.join(a.tiles, "annotations"))
        shutil.copy(os.path.join(a.plans, plan + ".png"), os.path.join(a.out, plan + ".png"))
        done = [i for i in info if i["drafted"]]
        out = {"image": plan + ".png", "model": f"stitched from {len(done)} of {len(info)} tiles ({entry['grid']})",
               "raw": json.dumps(task), "task": task, "finish_reason": "stop",
               "generation_tokens": sum(i["tokens"] or 0 for i in done), "seconds": round(sum(i["seconds"] or 0 for i in done), 1),
               "tiles": info, "warnings": warnings}
        with open(os.path.join(a.out, "annotations", plan + ".draft.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        cut = sum(i["cut_off"] for i in info)
        print(f"{plan}: {len(task['rooms'])} rooms from {sum(i['rooms'] for i in done)} tile rooms "
              f"({len(done)}/{len(info)} tiles drafted, {cut} cut off)")


if __name__ == "__main__":
    main()
