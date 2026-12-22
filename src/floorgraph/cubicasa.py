"""
CubiCasa5K model.svg -> FloorGraph.

What is read from the SVG (same conventions as CubiCasa's floortrans/loaders/house.py):
  <g class="Space <Class> ..."><polygon points="x,y x,y ..."/></g>   rooms
  <g id="Wall"> / <g id="Railing"> with a <polygon>                   barriers
  <g id="Door"> with a <polygon> (the opening rectangle in the wall)  doors
  An ancestor <g> whose class has the token "Floor" groups elements by storey
  (if there is none, everything is floor 0).

Coordinates are those of F1_scaled.png, as in CubiCasa's own loader.

How edges are found:
  * Door: probe a short distance out of both faces of the door rectangle; the
    room under each probe is an endpoint. A face with no room under it within
    the probe range is the exterior.
  * Open connection: two rooms whose boundaries touch (within `touch_tol` px)
    along at least `min_open_len` px that is not covered by a wall/railing.
"""
from __future__ import annotations

import re
from collections import defaultdict
from xml.dom import minidom

from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from floorgraph.schema import (FloorGraph, Node, Edge, Connection, EXTERIOR, DOOR, OPEN,
                               NON_NAVIGABLE_CLASSES, cubicasa_to_type)
from floorgraph.topology import clean_polygon, build_sides, nearest_side, rect_axes, point

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _polygon_of(g) -> Polygon | None:
    pol = next((c for c in g.childNodes if c.nodeName == "polygon"), None)
    if pol is None:
        return None
    nums = [float(v) for v in _NUM.findall(pol.getAttribute("points"))]
    pts = list(zip(nums[0::2], nums[1::2]))
    if len(pts) < 3:
        return None
    return Polygon(pts)


def _floor_of(g, floor_ids: dict) -> int:
    p = g.parentNode
    while p is not None and getattr(p, "tagName", None) == "g":
        if "Floor" in p.getAttribute("class").split():
            if p not in floor_ids:
                floor_ids[p] = len(floor_ids)
            return floor_ids[p]
        p = p.parentNode
    return 0


def parse_svg(path: str, width: float, height: float, *, simplify_tol: float = 2.0,
              touch_tol: float = 3.0, min_open_len: float = 20.0,
              probe_offsets=(4, 10, 20, 35), drop_classes=NON_NAVIGABLE_CLASSES) -> FloorGraph:
    doc = minidom.parse(path)
    floor_ids: dict = {}
    spaces, barriers, doors = [], defaultdict(list), []
    warnings = []

    for g in doc.getElementsByTagName("g"):
        gid, cls = g.getAttribute("id"), g.getAttribute("class")
        if gid in ("Wall", "Railing"):
            poly = _polygon_of(g)
            if poly is not None:
                barriers[_floor_of(g, floor_ids)].append(poly.buffer(0))
        elif gid == "Door":
            poly = _polygon_of(g)
            if poly is not None:
                doors.append((_floor_of(g, floor_ids), poly.buffer(0)))
        elif cls.startswith("Space "):
            tokens = cls.split()
            room_cls = tokens[1] if len(tokens) > 1 else "Undefined"
            if room_cls in drop_classes:
                continue
            raw = _polygon_of(g)
            poly = clean_polygon(raw, simplify_tol)
            if poly is None:
                warnings.append(f"skipped degenerate space {room_cls}")
                continue
            spaces.append({"cls": room_cls, "poly": poly, "floor": _floor_of(g, floor_ids)})

    graph = FloorGraph(width=width, height=height, source=path, warnings=warnings)

    # ---- nodes, named in reading order per type: hallway_1, bedroom_1, ...
    spaces.sort(key=lambda s: (s["floor"], round(s["poly"].centroid.y / 10), s["poly"].centroid.x))
    counters = defaultdict(int)
    for s in spaces:
        t = cubicasa_to_type(s["cls"])
        counters[t] += 1
        s["id"] = f"{t}_{counters[t]}"
        sides = build_sides(s["poly"])
        node = Node(id=s["id"], type=t, cubicasa_class=s["cls"],
                    polygon=[[round(sd.p0[0], 2), round(sd.p0[1], 2)] for sd in sides],  # vertex i -> i+1 is side i
                    floor=s["floor"], sides=sides)
        graph.nodes.append(node)

    by_floor = defaultdict(list)
    for s in spaces:
        by_floor[s["floor"]].append(s)
    trees = {f: STRtree([s["poly"] for s in ss]) for f, ss in by_floor.items()}

    def room_at(f, xy):
        if f not in trees:
            return None
        pt = point(xy)
        hits = [by_floor[f][i] for i in trees[f].query(pt) if by_floor[f][i]["poly"].covers(pt)]
        if not hits:
            return None
        return min(hits, key=lambda s: s["poly"].area)  # innermost if nested

    edges: list[Edge] = []

    # ---- doors
    for f, dpoly in doors:
        c, u, n, length, thick = rect_axes(dpoly)
        ends = []
        for sign in (1, -1):
            hit = None
            for off in probe_offsets:
                d = thick / 2 + off
                hit = room_at(f, (c[0] + sign * n[0] * d, c[1] + sign * n[1] * d))
                if hit is not None:
                    break
            ends.append(hit)
        a, b = ends
        if a is None and b is None:
            warnings.append(f"door at ({c[0]:.0f},{c[1]:.0f}) touches no room; dropped")
            continue
        if a is not None and b is not None and a is b:
            warnings.append(f"door at ({c[0]:.0f},{c[1]:.0f}) has {a['id']} on both faces; dropped")
            continue
        ida = a["id"] if a else EXTERIOR
        idb = b["id"] if b else EXTERIOR
        edges.append(Edge(len(edges), ida, idb, DOOR, [round(c[0], 2), round(c[1], 2)], f))

    # ---- open (wall-less) connections
    for f, ss in by_floor.items():
        wall_union = unary_union(barriers[f]).buffer(1.0) if barriers[f] else None
        door_union = unary_union([d for ff, d in doors if ff == f]).buffer(2.0) if doors else None
        grown = [s["poly"].buffer(touch_tol, join_style=2) for s in ss]
        tree = STRtree(grown)
        for i, s in enumerate(ss):
            for j in tree.query(grown[i]):
                if j <= i:
                    continue
                t = ss[j]
                overlap = s["poly"].intersection(t["poly"]).area
                if overlap > 0.1 * min(s["poly"].area, t["poly"].area):
                    warnings.append(f"{s['id']} and {t['id']} overlap; no open edge inferred")
                    continue
                shared = grown[i].intersection(grown[j])
                if wall_union is not None:
                    shared = shared.difference(wall_union)
                if door_union is not None:
                    shared = shared.difference(door_union)
                if shared.is_empty:
                    continue
                parts = list(getattr(shared, "geoms", [shared]))
                parts = [p for p in parts if p.area > 0]
                if not parts:
                    continue
                best = max(parts, key=lambda p: rect_axes(p)[3])
                if rect_axes(best)[3] < min_open_len:
                    continue
                ctr = best.centroid
                edges.append(Edge(len(edges), s["id"], t["id"], OPEN, [round(ctr.x, 2), round(ctr.y, 2)], f))

    graph.edges = edges

    # ---- attach openings to room sides, ordered clockwise
    for e in edges:
        for here, there in ((e.a, e.b), (e.b, e.a)):
            if here == EXTERIOR:
                continue
            node = graph.node(here)
            si, t = nearest_side(node.sides, e.position)
            node.sides[si].connections.append(Connection(e.id, there, e.kind, round(t, 4)))
    for node in graph.nodes:
        for s in node.sides:
            s.connections.sort(key=lambda c: c.t)

    return graph


def image_size(png_path: str) -> tuple[int, int]:
    from PIL import Image
    with Image.open(png_path) as im:
        return im.size


def parse_sample(folder: str, **kw) -> FloorGraph:
    """Parse a CubiCasa5K sample folder (model.svg + F1_scaled.png)."""
    import os
    w, h = image_size(os.path.join(folder, "F1_scaled.png"))
    return parse_svg(os.path.join(folder, "model.svg"), w, h, **kw)
