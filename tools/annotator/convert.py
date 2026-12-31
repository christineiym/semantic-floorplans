"""Conversions between the benchmark's task format and the annotator's editable format.

Task format (what the model writes and what ground truth uses):
    {"rooms": [{"id", "type", "polygon": [[x, y], ...] (0..1000), "sides": [{"dir", "links": [...]}, ...]}]}
    One side per polygon edge, clockwise on screen, side 0 the most north-facing. A link is a neighbour id,
    "|id" for an open connection, "exterior" / "|exterior" for the outside.

Editable format (what the annotator stores; sides are derived, never edited by hand):
    {"rooms": [{"uid", "type", "polygon": [[x, y], ...] (0..1000)}],
     "connections": [{"a": uid, "b": uid | "exterior", "kind": "door" | "open", "pos": [x, y] | null}]}
    `pos` marks where the opening is (0..1000); it decides which side of each room the link goes on.

`to_task` rebuilds sides, compass directions and neighbour order from the geometry with the same code the
ground-truth parser uses (floorgraph.topology.build_sides), so corrected files are directly gradeable.
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter, defaultdict

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from floorgraph.topology import build_sides, project_on_segment  # noqa: E402

EXTERIOR = "exterior"


def _px(poly, W, H):
    return [(p[0] / 1000 * W, p[1] / 1000 * H) for p in poly]


def _norm(p, W, H):
    return [round(p[0] / W * 1000, 1), round(p[1] / H * 1000, 1)]


def clockwise_px(poly_px):
    """Polygon in pixel space, clockwise on screen (y down), as shapely Polygon. None if unusable."""
    if len(poly_px) < 3:
        return None
    P = Polygon(poly_px)
    if P.area <= 0:
        return None
    # shapely's orientation is for y-up axes; on screen (y down) a "counter-clockwise" ring looks clockwise.
    if not P.exterior.is_ccw:
        P = Polygon(list(P.exterior.coords)[::-1])
    return P


def _side_midpoints(poly_px):
    return [((poly_px[i][0] + poly_px[(i + 1) % len(poly_px)][0]) / 2,
             (poly_px[i][1] + poly_px[(i + 1) % len(poly_px)][1]) / 2) for i in range(len(poly_px))]


def _facing_mid(sa, sb):
    """Middle of the stretch where two wall segments face each other (each side's own copy).
    Falls back to the closest points when they do not overlap."""
    d = sa.distance(sb)
    out = []
    for s1, s2 in ((sa, sb), (sb, sa)):
        part = s1.intersection(s2.buffer(d + 3.0, cap_style=2))
        if part.is_empty or part.length < 1e-6:
            return nearest_points(sa, sb)
        out.append(part.interpolate(0.5, normalized=True))
    return out[0], out[1]


# --------------------------------------------------------------------------- task -> editable

def from_task(task: dict, W: float, H: float) -> dict:
    """Model answer or ground truth -> editable rooms and connections."""
    rooms, by_id = [], {}
    for i, r in enumerate(task.get("rooms", [])):
        poly = r.get("polygon") or []
        if len(poly) < 3:
            continue
        uid = f"r{i + 1}"
        by_id[str(r.get("id"))] = (uid, r)
        rooms.append({"uid": uid, "type": str(r.get("type", "room")), "polygon": [[float(x), float(y)] for x, y in poly],
                      "type_confidence": r.get("type_confidence")})
    # mentions per room: (other, kind) -> list of the wall segments (pixels) the link sits on
    mentions = defaultdict(lambda: defaultdict(list))
    polys = {}
    for rid, (uid, r) in by_id.items():
        poly_px = _px(r["polygon"], W, H)
        polys[uid] = poly_px
        for si, s in enumerate(r.get("sides", []) or []):
            if si >= len(poly_px):
                continue
            seg = LineString([poly_px[si], poly_px[(si + 1) % len(poly_px)]])
            for l in s.get("links", []) or []:
                l = str(l).strip()
                kind = "open" if l.startswith("|") else "door"
                other = l.lstrip("|")
                if other != EXTERIOR and other not in by_id:
                    continue
                o_uid = EXTERIOR if other == EXTERIOR else by_id[other][0]
                mentions[uid][(o_uid, kind)].append(seg)
    conns, seen = [], set()
    for a, d in mentions.items():
        for (b, kind), segs in d.items():
            if b == EXTERIOR:
                for sg in segs:
                    c = sg.interpolate(0.5, normalized=True)
                    conns.append({"a": a, "b": EXTERIOR, "kind": kind, "pos": _norm((c.x, c.y), W, H)})
                continue
            key = (min(a, b), max(a, b), kind)
            if key in seen:
                continue
            seen.add(key)
            back = list(mentions.get(b, {}).get((a, kind), []))
            n = max(len(segs), len(back))  # a pair listed once is still one connection (grader's rule)
            for k in range(n):
                sa = segs[k] if k < len(segs) else None
                sb = back[k] if k < len(back) else None
                # the opening is where the two walls meet: the closest points of the two side segments
                if sa is not None and sb is not None:
                    pa, pb = _facing_mid(sa, sb)
                elif sa is not None:
                    pa, pb = nearest_points(sa, Polygon(polys[b]).exterior)
                else:
                    pa, pb = nearest_points(sb, Polygon(polys[a]).exterior)
                conns.append({"a": a, "b": b, "kind": kind, "pos": _norm(((pa.x + pb.x) / 2, (pa.y + pb.y) / 2), W, H)})
    return {"rooms": rooms, "connections": conns}


# --------------------------------------------------------------------------- editable -> task

def _opening_point(Pa: Polygon, Pb: Polygon | None, pos_px):
    if pos_px is not None:
        return pos_px
    if Pb is None:
        return None
    a, b = nearest_points(Pa.exterior, Pb.exterior)
    return ((a.x + b.x) / 2, (a.y + b.y) / 2)


def _place(sides, p):
    """(side index, t) of the side nearest to point p."""
    best = (float("inf"), 0, 0.0)
    for i, s in enumerate(sides):
        d, t = project_on_segment(p, s.p0, s.p1)
        if d < best[0] - 1e-9:
            best = (d, i, t)
    return best[1], best[2]


def to_task(ed: dict, W: float, H: float, renumber: bool = True) -> tuple[dict, list[str]]:
    """Editable -> task format with derived sides. Returns (task, warnings)."""
    warnings = []
    geo = {}
    for r in ed.get("rooms", []):
        P = clockwise_px(_px(r.get("polygon", []), W, H))
        if P is None:
            warnings.append(f"room {r.get('uid')} ({r.get('type')}) has fewer than 3 points or no area: left out")
            continue
        if not P.is_valid:
            warnings.append(f"room {r['uid']} ({r['type']}) outline crosses itself")
        geo[r["uid"]] = (r, P, build_sides(P))
    # ids: <type>_<n> in reading order (top to bottom, left to right), like ground truth
    order = sorted(geo, key=lambda u: (round(geo[u][1].centroid.y, -1), geo[u][1].centroid.x))
    counts, ids = Counter(), {}
    for u in order:
        t = geo[u][0]["type"] or "room"
        counts[t] += 1
        ids[u] = f"{t}_{counts[t]}" if renumber else u
    links = defaultdict(list)  # uid -> [(side, t, text)]
    for c in ed.get("connections", []):
        a, b, kind = c.get("a"), c.get("b"), c.get("kind", "door")
        pos = c.get("pos")
        pos_px = (pos[0] / 1000 * W, pos[1] / 1000 * H) if pos else None
        if a not in geo or (b != EXTERIOR and b not in geo):
            warnings.append(f"connection {a}–{b} refers to a missing room: left out")
            continue
        if a == b:
            warnings.append(f"connection from {a} to itself: left out")
            continue
        pre = "|" if kind == "open" else ""
        Pa = geo[a][1]
        Pb = None if b == EXTERIOR else geo[b][1]
        p = _opening_point(Pa, Pb, pos_px)
        if p is None:
            warnings.append(f"exterior connection on {a} has no position: left out")
            continue
        si, t = _place(geo[a][2], p)
        links[a].append((si, t, pre + (EXTERIOR if b == EXTERIOR else ids[b])))
        if b != EXTERIOR:
            sj, tb = _place(geo[b][2], p)
            links[b].append((sj, tb, pre + ids[a]))
    rooms = []
    for u in order:
        r, P, sides = geo[u]
        pts = list(P.exterior.coords)[:-1]
        # polygon starts at side 0's first point, so polygon[i]..polygon[i+1] is side i
        start = min(range(len(pts)), key=lambda i: math.dist(pts[i], sides[0].p0))
        pts = pts[start:] + pts[:start]
        out_sides = [{"dir": s.direction, "links": []} for s in sides]
        for si, t, text in sorted(links[u], key=lambda x: (x[0], x[1])):
            out_sides[si]["links"].append(text)
        room = {"id": ids[u], "type": r["type"], "polygon": [[int(round(x / W * 1000)), int(round(y / H * 1000))] for x, y in pts],
                "sides": out_sides}
        rooms.append(room)
    isolated = [x["id"] for x in rooms if not any(s["links"] for s in x["sides"])]
    if isolated and len(rooms) > 1:
        warnings.append("rooms with no connection: " + ", ".join(isolated))
    return {"rooms": rooms}, warnings


def strip_json(raw: str):
    """First JSON value in a model response (tolerates ```json fences). None if there is none."""
    import json
    import re
    s = re.sub(r"```(?:json)?", "", raw or "")
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[min(starts):])
    except json.JSONDecodeError:
        return None
    if isinstance(obj, list):
        obj = {"rooms": obj}
    return obj if isinstance(obj, dict) and isinstance(obj.get("rooms"), list) else None
