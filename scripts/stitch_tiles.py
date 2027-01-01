"""Stitch tile drafts (make_crops.py tiles + draft.py answers) back into one draft per plan.

    python scripts/stitch_tiles.py --tiles runs/schools/tiles_2x2 --plans runs/schools/whole --out runs/schools/stitched

For each plan:
  * every tile answer's rooms are mapped back to plan coordinates (tiles.json gives each tile's box);
  * a room seen in two overlapping tiles is merged: if 60% or more of the smaller outline lies inside the larger, they are one
    room, and the larger outline and its type are kept;
  * each room keeps the outline, sides and wall directions the model gave it in the tile where it's drawn largest;
    links from other tiles' copies of the same room go on the kept outline's wall with the same direction, nearest to
    where they were (rebuilding sides from the geometry instead put many links on walls that don't face each other);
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
from convert import EXTERIOR, strip_json  # noqa: E402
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
    """One plan from its tiles. Each room keeps the outline, sides and wall directions the model gave it in the tile
    where it's drawn largest; links seen in other tiles' copies of the same room go on the kept outline's wall with the
    same direction, nearest to where they were (any wall if no direction matches)."""
    W, H = entry["source_size"]
    copies = defaultdict(list)  # uid -> [{tile, pts, P, type, sides: [{dir, links: [text]}], mids}]
    reps = []  # (uid, P, tile) of the first copy, for matching
    info = []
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
            for u, Q, tile in reps:
                if tile != t["image"] and P.intersection(Q).area >= COVER * min(P.area, Q.area):
                    uid = u
                    break
            if uid is None:
                uid = f"u{len(reps) + 1}"
                reps.append((uid, P, t["image"]))
            local[r["id"]] = (uid, r, pts, P)
        for rid, (uid, r, pts, P) in local.items():
            sides, mids = [], []
            for si, sd in enumerate(r.get("sides", [])):
                a, b = pts[si % len(pts)], pts[(si + 1) % len(pts)]
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                links = []
                for l in sd.get("links", []):
                    bar = "|" if str(l).startswith("|") else ""
                    tgt = str(l).lstrip("|")
                    if tgt == EXTERIOR:
                        if min(mid[0] / W, (W - mid[0]) / W, mid[1] / H, (H - mid[1]) / H) <= EDGE:
                            links.append(bar + EXTERIOR)
                    elif tgt in local and local[tgt][0] != uid:
                        links.append(bar + local[tgt][0])
                sides.append({"dir": sd.get("dir"), "links": links})
                mids.append(mid)
            copies[uid].append({"tile": t["image"], "pts": pts, "P": P, "type": r.get("type"), "sides": sides, "mids": mids})
    rooms = {}
    for uid, cs in copies.items():
        keep = max(cs, key=lambda c: c["P"].area)
        sides = [{"dir": sd["dir"], "links": list(sd["links"])} for sd in keep["sides"]]
        for c in cs:
            if c is keep:
                continue
            for sd, mid in zip(c["sides"], c["mids"]):
                for l in sd["links"]:
                    same = [i for i, k in enumerate(sides) if k["dir"] == sd["dir"]] or list(range(len(sides)))
                    i = min(same, key=lambda i: math.dist(mid, keep["mids"][i]))
                    sides[i]["links"].append(l)
        # one link per neighbour: a door wins over an open connection
        seen = {}
        for i, sd in enumerate(sides):
            for l in sd["links"]:
                tgt = l.lstrip("|")
                if tgt not in seen or (not l.startswith("|") and seen[tgt][1].startswith("|")):
                    seen[tgt] = (i, l)
        for sd in sides:
            sd["links"] = []
        for i, l in seen.values():
            sides[i]["links"].append(l)
        rooms[uid] = {"type": keep["type"], "pts": keep["pts"], "P": keep["P"], "sides": sides}
    # ids like the model's: <type>_<n> in reading order
    order = sorted(rooms, key=lambda u: (round(rooms[u]["P"].centroid.y / H * 100), rooms[u]["P"].centroid.x))
    cnt, ids = defaultdict(int), {}
    for u in order:
        t_ = rooms[u]["type"] or "room"
        cnt[t_] += 1
        ids[u] = f"{t_}_{cnt[t_]}"
    task = {"rooms": []}
    for u in order:
        r = rooms[u]
        task["rooms"].append({"id": ids[u], "type": r["type"],
                              "polygon": [[round(x / W * 1000, 1), round(y / H * 1000, 1)] for x, y in r["pts"]],
                              "sides": [{"dir": sd["dir"], "links": [("|" if l.startswith("|") else "") +
                                                                    (EXTERIOR if l.lstrip("|") == EXTERIOR else ids[l.lstrip("|")])
                                                                    for l in sd["links"]]} for sd in r["sides"]]})
    return task, info, []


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
