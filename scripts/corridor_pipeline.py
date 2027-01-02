"""Two-step drafting for large plans: corridors first (step 1), then the trained model on the regions between them (step 2).

Step 1 gives corridor outlines (semi-manual: hallway rectangles drawn in the correction tool; or, for the CubiCasa test,
the true corridors). This module then
  * splits the building into regions: the footprint minus the corridors; tiny regions join their nearest neighbour,
    very large ones are halved along their long side (15% overlap);
  * crops each region with a margin that takes in the bordering corridor strip, enlarged to 1,024 px if smaller
    (crop_regions);
  * after the model has drafted every crop, stitches one plan (stitch_with_corridors):
      - every answer room goes back to plan coordinates;
      - an answer room lying mostly (>= 50%) on a known corridor *is* that corridor: it's dropped and its links move to
        the corridor;
      - a room seen in two crops is kept once (60% of the smaller outline inside the larger; the larger outline and
        the model's own sides are kept, links from the other copy go on the same-direction wall);
      - corridors get sides from their geometry; each link to a corridor goes on the corridor wall nearest the room's
        wall; touching corridors are joined by an open connection;
      - a link to the outside is kept only if its wall lies on the footprint's edge.
Used by scripts/hallway_test.py (CubiCasa test) and scripts/school_corridors.py (school plans).
"""
import json
import math
import os
import sys
from collections import defaultdict

from PIL import Image
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import nearest_points, unary_union

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from convert import EXTERIOR, clockwise_px  # noqa: E402
from floorgraph.topology import build_sides  # noqa: E402
from stitch_tiles import tile_task  # noqa: E402

MAX_SIDE = 1024
CORRIDOR_SHARE = 0.5   # an answer room this much on a corridor is the corridor
COVER = 0.6            # duplicate rooms across crops
MIN_REGION = 0.02      # of the footprint area: smaller regions join a neighbour
MAX_REGION = 0.45      # larger regions are halved
MARGIN = 0.04          # crop margin, share of the plan's long side
GAP = 0.008            # corridors are widened by this (share of long side) to close gaps at walls
EDGE = 0.015           # an outside link's wall must be this close to the footprint edge


def _polys(g):
    if g.is_empty:
        return []
    return list(g.geoms) if isinstance(g, MultiPolygon) or hasattr(g, "geoms") else [g]


def _nearest_split(region, corridors, W, H, scale=4):
    """Split a region into parts, each the points nearest one corridor segment (raster Voronoi of the segments)."""
    from scipy import ndimage
    import numpy as np
    from shapely import affinity
    w, h = W // scale + 1, H // scale + 1
    ys, xs = np.mgrid[0:h, 0:w]
    dist = []
    for c in corridors:
        cm = np.zeros((h, w), bool)
        x0, y0, x1, y1 = [int(v / scale) for v in c.bounds]
        cm[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
        dist.append(ndimage.distance_transform_edt(~cm))
    lab = np.argmin(np.stack(dist), axis=0)
    parts = []
    for k in range(len(corridors)):
        m = lab == k
        rows = []
        for y in range(h):
            xs_ = np.flatnonzero(np.diff(np.concatenate([[0], m[y].astype(np.int8), [0]])))
            rows += [box(a * scale, y * scale, b * scale, (y + 1) * scale) for a, b in zip(xs_[::2], xs_[1::2])]
        if rows:
            cell = unary_union(rows)
            piece = region.intersection(cell)
            parts += [p for p in _polys(piece) if p.geom_type == "Polygon" and p.area > 0]
    return parts


def regions(corridors, footprint, W, H, split="halve"):
    """Region polygons (plan pixels) between corridors. corridors: shapely polygons.
    split: how a large region is divided: "halve" (area above MAX_REGION of the footprint: two overlapping halves
    along its long side) or "nearest" (bounding box above MAX_REGION of the footprint's bounding box: by nearest
    corridor segment, so a ring of rooms around a corridor loop is cut into the stretch along each segment; small
    pieces then join their nearest neighbour)."""
    L = max(W, H)
    free = footprint.difference(unary_union([c.buffer(GAP * L, join_style=2) for c in corridors])) if corridors else footprint
    parts = [p for p in _polys(free) if p.geom_type == "Polygon" and p.area > 0]
    parts.sort(key=lambda p: -p.area)
    total = footprint.area
    big = [p for p in parts if p.area >= MIN_REGION * total] or parts[:1]
    for p in parts:
        if p in big:
            continue
        j = min(range(len(big)), key=lambda k: big[k].distance(p))
        big[j] = unary_union([big[j], p])
    out = []
    if split == "nearest" and corridors:
        fb = box(*footprint.bounds).area
        for p in big:
            # judged by the crop it would need: a thin ring of rooms around a corridor loop has little area but a
            # bounding box as large as the whole plan
            if box(*p.bounds).area <= MAX_REGION * fb:
                out.append(p)
                continue
            pieces = sorted(_nearest_split(p, corridors, W, H), key=lambda q: -q.area)
            keep = [q for q in pieces if q.area >= MIN_REGION * total] or pieces[:1]
            for q in pieces:
                if q in keep:
                    continue
                j = min(range(len(keep)), key=lambda k: keep[k].distance(q))
                keep[j] = unary_union([keep[j], q])
            out += keep
        return out
    for p in big:
        if p.area > MAX_REGION * total:
            x0, y0, x1, y1 = p.bounds
            if x1 - x0 >= y1 - y0:
                m, o = (x0 + x1) / 2, 0.075 * (x1 - x0)
                halves = [box(x0, y0, m + o, y1), box(m - o, y0, x1, y1)]
            else:
                m, o = (y0 + y1) / 2, 0.075 * (y1 - y0)
                halves = [box(x0, y0, x1, m + o), box(x0, m - o, x1, y1)]
            out += [p.intersection(h) for h in halves if not p.intersection(h).is_empty]
        else:
            out.append(p)
    return out


def crop_regions(image_path, plan, regs, out_dir):
    """One crop per region (+ margin), enlarged to 1,024 px if smaller. Returns tile entries like make_crops.py."""
    im = Image.open(image_path).convert("RGB")
    W, H = im.size
    L = max(W, H)
    os.makedirs(out_dir, exist_ok=True)
    tiles = []
    for k, r in enumerate(regs, 1):
        x0, y0, x1, y1 = r.bounds
        m = MARGIN * L
        bx = (max(0, int(x0 - m)), max(0, int(y0 - m)), min(W, int(math.ceil(x1 + m))), min(H, int(math.ceil(y1 + m))))
        t = im.crop(bx)
        if max(t.size) < MAX_SIDE:
            f = MAX_SIDE / max(t.size)
            t = t.resize((round(t.width * f), round(t.height * f)), Image.LANCZOS)
        name = f"{plan}__region{k}.png"
        t.save(os.path.join(out_dir, name))
        tiles.append({"image": name, "box": list(bx)})
    return {"plan": plan, "source_size": [W, H], "grid": "regions", "tiles": tiles}


def _mid(pts, i):
    a, b = pts[i % len(pts)], pts[(i + 1) % len(pts)]
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def stitch_with_corridors(entry, ann, corridors, footprint, corridor_type="hallway"):
    """corridors: list of (shapely polygon in plan px, type or None). Returns (task, info)."""
    W, H = entry["source_size"]
    L = max(W, H)
    C = [c for c, _ in corridors]
    copies = defaultdict(list)
    reps, info = [], []
    corr_links = defaultdict(list)  # corridor index -> [(target uid or 'exterior', kind, point)]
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
            over = [P.intersection(c).area for c in C]
            if over and max(over) >= CORRIDOR_SHARE * P.area:
                local[r["id"]] = (f"C{over.index(max(over))}", r, pts, P)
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
                mid = _mid(pts, si)
                links = []
                for l in sd.get("links", []):
                    bar = "|" if str(l).startswith("|") else ""
                    tgt = str(l).lstrip("|")
                    if tgt == EXTERIOR:
                        if footprint.exterior.distance(Point(mid)) <= EDGE * L:
                            links.append(bar + EXTERIOR)
                    elif tgt in local and local[tgt][0] != uid:
                        links.append(bar + local[tgt][0])
                sides.append({"dir": sd.get("dir"), "links": links})
                mids.append(mid)
            if uid.startswith("C"):  # links drawn from the model's corridor room: they belong to the corridor
                for sd, mid in zip(sides, mids):
                    for l in sd["links"]:
                        corr_links[int(uid[1:])].append((l.lstrip("|"), "open" if l.startswith("|") else "door", mid))
                continue
            copies[uid].append({"tile": t["image"], "pts": pts, "P": P, "type": r.get("type"), "sides": sides, "mids": mids})
    # rooms: keep the largest copy; move other copies' links to the same-direction wall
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
                    sides[min(same, key=lambda i: math.dist(mid, keep["mids"][i]))]["links"].append(l)
        rooms[uid] = {"type": keep["type"], "pts": keep["pts"], "P": keep["P"], "sides": sides, "mids": keep["mids"]}
    # corridors: geometry sides; links from rooms (reverse of their corridor links) and from the model's corridor rooms
    corr = {}
    for k, (cp, ctype) in enumerate(corridors):
        Pc = clockwise_px(list(cp.exterior.coords)[:-1])
        if Pc is None:
            continue
        sides = build_sides(Pc)
        pts = list(Pc.exterior.coords)[:-1]
        start = min(range(len(pts)), key=lambda i: math.dist(pts[i], sides[0].p0))
        pts = pts[start:] + pts[:start]
        corr[f"C{k}"] = {"type": ctype or corridor_type, "pts": pts, "P": Pc,
                         "sides": [{"dir": s.direction, "links": []} for s in sides], "mids": [_mid(pts, i) for i in range(len(pts))]}

    def put(node, target, kind, point):
        i = min(range(len(node["sides"])), key=lambda i: math.dist(point, node["mids"][i]))
        node["sides"][i]["links"].append(("|" if kind == "open" else "") + target)

    for uid, r in rooms.items():
        for sd, mid in zip(r["sides"], r["mids"]):
            for l in sd["links"]:
                tgt = l.lstrip("|")
                if tgt in corr:
                    put(corr[tgt], uid, "open" if l.startswith("|") else "door", mid)
    for k, lst in corr_links.items():
        cid = f"C{k}"
        if cid not in corr:
            continue
        for tgt, kind, mid in lst:
            if tgt in rooms:
                put(corr[cid], tgt, kind, mid)
                # and the reverse on the room, if it doesn't list the corridor yet
                if not any(l.lstrip("|") == cid for sd in rooms[tgt]["sides"] for l in sd["links"]):
                    put(rooms[tgt], cid, kind, mid)
            elif tgt == EXTERIOR:
                put(corr[cid], EXTERIOR, kind, mid)
    ids_c = list(corr)
    for i, a in enumerate(ids_c):
        for b in ids_c[i + 1:]:
            if corr[a]["P"].distance(corr[b]["P"]) <= 2 * GAP * L:
                pa, pb = nearest_points(corr[a]["P"], corr[b]["P"])
                p = ((pa.x + pb.x) / 2, (pa.y + pb.y) / 2)
                put(corr[a], b, "open", p)
                put(corr[b], a, "open", p)
    nodes = {**rooms, **corr}
    # one link per neighbour per node (door wins over open)
    for n in nodes.values():
        seen = {}
        for i, sd in enumerate(n["sides"]):
            for l in sd["links"]:
                tgt = l.lstrip("|")
                if tgt not in seen or (not l.startswith("|") and seen[tgt][1].startswith("|")):
                    seen[tgt] = (i, l)
        for sd in n["sides"]:
            sd["links"] = []
        for i, l in seen.values():
            n["sides"][i]["links"].append(l)
    order = sorted(nodes, key=lambda u: (round(nodes[u]["P"].centroid.y / H * 100), nodes[u]["P"].centroid.x))
    cnt, ids = defaultdict(int), {}
    for u in order:
        t_ = nodes[u]["type"] or "room"
        cnt[t_] += 1
        ids[u] = f"{t_}_{cnt[t_]}"
    task = {"rooms": []}
    for u in order:
        n = nodes[u]
        task["rooms"].append({"id": ids[u], "type": n["type"], "corridor": u.startswith("C"),
                              "polygon": [[round(x / W * 1000, 1), round(y / H * 1000, 1)] for x, y in n["pts"]],
                              "sides": [{"dir": sd["dir"], "links": [("|" if l.startswith("|") else "") +
                                                                    (EXTERIOR if l.lstrip("|") == EXTERIOR else ids[l.lstrip("|")])
                                                                    for l in sd["links"] if l.lstrip("|") in ids or l.lstrip("|") == EXTERIOR]}
                                        for sd in n["sides"]]})
    return task, info
