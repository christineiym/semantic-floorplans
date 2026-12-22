"""
Synthetic floorplans written in CubiCasa5K's on-disk format (model.svg + F1_scaled.png),
with the intended connectivity recorded independently of the parser. Used as test
fixtures and to exercise the pipeline when the real dataset is not available.

Layouts are spine apartments: a corridor with rooms on both sides, plus optional
features that matter for the graph format: an L-shaped living room that the
corridor opens into without a wall, a kitchen open to the living room, a closet
reached only through a bedroom, a patio door to the exterior, and two storeys.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import box, LineString, Polygon
from shapely.ops import unary_union

from floorgraph.render import render_svg
from floorgraph.schema import EXTERIOR, DOOR, OPEN


@dataclass
class Layout:
    width: int
    height: int
    cells: dict = field(default_factory=dict)          # name -> {"poly", "cls", "floor"}
    links: list = field(default_factory=list)          # (a, b, kind); b may be EXTERIOR
    walls: list = field(default_factory=list)          # {"poly", "external", "doors": [poly], "windows": [poly], "floor"}


def _partition(rng, a, b, k, min_w):
    if k <= 1 or (b - a) < k * min_w:
        k = max(1, int((b - a) // min_w))
    cuts = sorted(rng.uniform(0, 1, k - 1)) if k > 1 else []
    xs = [a] + [a + c * (b - a) for c in cuts] + [b]
    # enforce min width by relaxing towards uniform
    for _ in range(50):
        widths = np.diff(xs)
        if widths.min() >= min_w:
            break
        xs = [0.5 * x + 0.5 * (a + i * (b - a) / k) for i, x in enumerate(xs)]
    return [float(round(x)) for x in xs]


def _floor_layout(rng, n_rooms: int, ox: float, floor: int, layout: Layout, prefix: str):
    W = float(rng.integers(650, 1000))
    H = float(rng.integers(480, 720))
    m = 60.0
    x0, y0, x1, y1 = ox + m, m, ox + m + W, m + H
    ch = float(rng.integers(70, 100))
    th = round((H - ch) * rng.uniform(0.45, 0.6))
    yc0, yc1 = y0 + th, y0 + th + ch

    n_band = max(2, n_rooms - 1)
    k_top = max(1, n_band // 2 + int(rng.integers(0, 2)))
    k_bot = max(1, n_band - k_top)
    use_L = bool(rng.random() < 0.5)

    cells = {}
    if use_L:
        xa = x1 - float(rng.integers(220, 320))
        top_xs = _partition(rng, x0, xa, max(1, k_top - 1), 120)
        cells[f"{prefix}living"] = (Polygon([(xa, y0), (x1, y0), (x1, yc1), (xa, yc1)]), "LivingRoom")
        corridor = box(x0, yc0, xa, yc1)
    else:
        top_xs = _partition(rng, x0, x1, k_top, 120)
        corridor = box(x0, yc0, x1, yc1)
    bot_xs = _partition(rng, x0, x1, k_bot, 120)
    top = [box(top_xs[i], y0, top_xs[i + 1], yc0) for i in range(len(top_xs) - 1)]
    bot = [box(bot_xs[i], yc1, bot_xs[i + 1], y1) for i in range(len(bot_xs) - 1)]
    cells[f"{prefix}corridor"] = (corridor, "HallWay" if rng.random() < 0.7 else "Entry")

    band = [("t", i, p) for i, p in enumerate(top)] + [("b", i, p) for i, p in enumerate(bot)]
    names = {}
    if not use_L:
        li = int(np.argmax([p.area for _, _, p in band]))
        names[li] = (f"{prefix}living", "LivingRoom")
    living_name = f"{prefix}living"
    living_poly = cells[living_name][0] if use_L else band[li][2]

    free = [i for i in range(len(band)) if i not in names]
    # kitchen: a band cell sharing a wall with living
    kitchen_open = False
    kit = [i for i in free if band[i][2].intersection(living_poly).length > 60]
    if kit:
        ki = kit[0]
        names[ki] = (f"{prefix}kitchen", "Kitchen")
        free.remove(ki)
        kitchen_open = bool(rng.random() < 0.6)
    elif free:
        ki = free.pop(0)
        names[ki] = (f"{prefix}kitchen", "Kitchen")
    # bathroom: smallest remaining
    if free:
        bi = min(free, key=lambda i: band[i][2].area)
        names[bi] = (f"{prefix}bath", "Bath")
        free.remove(bi)
    nbed = 0
    for i in free:
        nbed += 1
        names[i] = (f"{prefix}bed{nbed}", "Bedroom")
    for i, (nm, cls) in names.items():
        cells[nm] = (band[i][2], cls)

    # closet carved from the end of a bedroom, reached only through that bedroom
    closet_of = None
    beds = [nm for nm, (_, c) in cells.items() if c == "Bedroom"]
    if beds and rng.random() < 0.5:
        bname = beds[0]
        bp = cells[bname][0]
        bx0, by0, bx1, by1 = bp.bounds
        if bx1 - bx0 > 200:
            cw = 80.0
            # closet takes the outer-wall end of the bedroom, away from the corridor
            if by0 < yc0:  # top band: corridor below
                closet = box(bx1 - cw, by0, bx1, by0 + (by1 - by0) * 0.5)
            else:
                closet = box(bx1 - cw, by0 + (by1 - by0) * 0.5, bx1, by1)
            cells[bname] = (bp.difference(closet), "Bedroom")
            cells[f"{prefix}closet"] = (closet, "Closet")
            closet_of = bname

    links = []
    corr = f"{prefix}corridor"
    for nm, (p, cls) in cells.items():
        if nm == corr:
            continue
        if nm == f"{prefix}closet":
            links.append((nm, closet_of, DOOR))
        elif nm == f"{prefix}kitchen" and kitchen_open:
            links.append((nm, living_name, OPEN))
        elif nm == living_name and use_L:
            links.append((corr, nm, OPEN))
        elif p.intersection(cells[corr][0]).length > 60:
            links.append((nm, corr, DOOR))
        else:
            links.append((nm, living_name, DOOR))
    if kit and not kitchen_open and f"{prefix}kitchen" in cells:
        pass  # kitchen reached from the corridor only
    links.append((corr, EXTERIOR, DOOR))                        # front door at the corridor's west end
    patio = bool(rng.random() < 0.4)
    if patio:
        links.append((living_name, EXTERIOR, DOOR))

    # ---- walls: every shared boundary that is not an open link, plus the outline
    t_int, t_ext = 8.0, 14.0
    open_pairs = {frozenset((a, b)) for a, b, k in links if k == OPEN}
    door_pairs = {}
    for a, b, k in links:
        if k == DOOR:
            door_pairs.setdefault(frozenset((a, b)), 0)
            door_pairs[frozenset((a, b))] += 1

    wall_list = []
    nms = list(cells)
    for i in range(len(nms)):
        for j in range(i + 1, len(nms)):
            a, b = nms[i], nms[j]
            shared = cells[a][0].boundary.intersection(cells[b][0].boundary)
            pieces = [g for g in getattr(shared, "geoms", [shared]) if g.geom_type == "LineString" and g.length > 1]
            pieces = _merge_lines(pieces)
            if not pieces or frozenset((a, b)) in open_pairs:
                continue
            for k, ln in enumerate(sorted(pieces, key=lambda g: -g.length)):
                w = {"line": ln, "poly": ln.buffer(t_int / 2, cap_style=3), "external": False,
                     "doors": [], "windows": [], "floor": floor, "pair": (a, b)}
                if k == 0 and frozenset((a, b)) in door_pairs:
                    w["doors"].append(_opening(rng, ln, t_int, float(rng.integers(30, 40))))
                wall_list.append(w)
    outline = unary_union([p for p, _ in cells.values()]).envelope
    ox0, oy0, ox1, oy1 = outline.bounds
    sides = {"N": LineString([(ox0, oy0), (ox1, oy0)]), "E": LineString([(ox1, oy0), (ox1, oy1)]),
             "S": LineString([(ox1, oy1), (ox0, oy1)]), "W": LineString([(ox0, oy1), (ox0, oy0)])}
    for sname, ln in sides.items():
        w = {"line": ln, "poly": ln.buffer(t_ext / 2, cap_style=3), "external": True,
             "doors": [], "windows": [], "floor": floor, "pair": None}
        if sname == "W":  # front door on the corridor
            mid = (yc0 + yc1) / 2
            w["doors"].append(_opening_at(ln, (ox0, mid), t_ext, 38.0))
        if sname == "N" and patio:
            lp = cells[living_name][0]
            cx = (lp.bounds[0] + lp.bounds[2]) / 2
            w["doors"].append(_opening_at(ln, (cx, oy0), t_ext, 60.0))
        if sname in ("N", "S"):
            for nm, (p, cls) in cells.items():
                if cls == "Bedroom" and p.boundary.intersection(ln).length > 100:
                    bx0, _, bx1, _ = p.bounds
                    w["windows"].append(_opening_at(ln, ((bx0 + bx1) / 2 + 25, ln.coords[0][1]), t_ext, 70.0))
        wall_list.append(w)

    wall_union = unary_union([w["poly"] for w in wall_list])
    for nm, (p, cls) in cells.items():
        room = p.difference(wall_union)
        if room.geom_type == "MultiPolygon":
            room = max(room.geoms, key=lambda g: g.area)
        layout.cells[nm] = {"poly": room, "cls": cls, "floor": floor, "cell": p}
    layout.links.extend(links)
    layout.walls.extend(wall_list)
    return x1 + m


def _merge_lines(pieces):
    from shapely.ops import linemerge
    if not pieces:
        return []
    merged = linemerge(pieces)
    return [g for g in getattr(merged, "geoms", [merged]) if g.length > 1]


def _opening(rng, line: LineString, thick: float, width: float) -> Polygon:
    L = line.length
    margin = width / 2 + 14
    if L < 2 * margin:
        width = max(16.0, L - 28)
        margin = width / 2 + 14
    s = rng.uniform(margin, max(margin, L - margin))
    p = line.interpolate(s)
    return _opening_at(line, (p.x, p.y), thick, width)


def _opening_at(line: LineString, center, thick: float, width: float) -> Polygon:
    (ax, ay), (bx, by) = line.coords[0], line.coords[-1]
    L = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
    u = ((bx - ax) / L, (by - ay) / L)
    n = (-u[1], u[0])
    cx, cy = center
    hw, ht = width / 2, thick / 2
    return Polygon([(cx - u[0] * hw - n[0] * ht, cy - u[1] * hw - n[1] * ht),
                    (cx + u[0] * hw - n[0] * ht, cy + u[1] * hw - n[1] * ht),
                    (cx + u[0] * hw + n[0] * ht, cy + u[1] * hw + n[1] * ht),
                    (cx - u[0] * hw + n[0] * ht, cy - u[1] * hw + n[1] * ht)])


def make_layout(seed: int, n_rooms: int = 6, floors: int = 1, transpose: bool | None = None) -> Layout:
    rng = np.random.default_rng(seed)
    layout = Layout(0, 0)
    ox = 0.0
    for f in range(floors):
        prefix = f"f{f}_" if floors > 1 else ""
        ox = _floor_layout(rng, n_rooms, ox, f, layout, prefix)
    layout.width = int(ox)
    layout.height = int(max(w["poly"].bounds[3] for w in layout.walls) + 60)
    if transpose is None:
        transpose = bool(rng.random() < 0.3)
    if transpose:
        _transpose(layout)
    return layout


def _transpose(layout: Layout):
    from shapely.affinity import affine_transform
    T = [0, 1, 1, 0, 0, 0]  # (x, y) -> (y, x)
    for c in layout.cells.values():
        c["poly"] = affine_transform(c["poly"], T)
        c["cell"] = affine_transform(c["cell"], T)
    for w in layout.walls:
        w["poly"] = affine_transform(w["poly"], T)
        w["doors"] = [affine_transform(d, T) for d in w["doors"]]
        w["windows"] = [affine_transform(d, T) for d in w["windows"]]
    layout.width, layout.height = layout.height, layout.width


def _pts(poly: Polygon) -> str:
    return "".join(f"{x:.2f},{y:.2f} " for x, y in list(poly.exterior.coords)[:-1])


def write_svg(layout: Layout, path: str):
    floors = sorted({c["floor"] for c in layout.cells.values()})
    out = [f'<?xml version="1.0" encoding="UTF-8"?>',
           f'<svg xmlns="http://www.w3.org/2000/svg" width="{layout.width}" height="{layout.height}">',
           '<g class="Model">']
    for f in floors:
        out.append(f'<g class="Floor"><g class="Floorplan Floor-{f + 1}">')
        for nm, c in layout.cells.items():
            if c["floor"] != f:
                continue
            out.append(f'<g class="Space {c["cls"]} " id="{nm}"><polygon points="{_pts(c["poly"])}"/></g>')
        for w in layout.walls:
            if w["floor"] != f:
                continue
            cls = "Wall External" if w["external"] else "Wall"
            out.append(f'<g id="Wall" class="{cls}"><polygon points="{_pts(w["poly"])}"/>')
            for d in w["doors"]:
                out.append(f'<g id="Door" class="Door Swing Beside"><polygon points="{_pts(d)}"/></g>')
            for d in w["windows"]:
                out.append(f'<g id="Window" class="Window Regular"><polygon points="{_pts(d)}"/></g>')
            out.append('</g>')
        out.append('</g></g>')
    out.append('</g></svg>')
    with open(path, "w") as fh:
        fh.write("\n".join(out))


def write_sample(folder: str, seed: int, n_rooms: int = 6, floors: int = 1, transpose=None) -> dict:
    """Write a CubiCasa-style sample folder; returns the intended links keyed by cell name."""
    os.makedirs(folder, exist_ok=True)
    lay = make_layout(seed, n_rooms, floors, transpose)
    svg = os.path.join(folder, "model.svg")
    write_svg(lay, svg)
    render_svg(svg, lay.width, lay.height, os.path.join(folder, "F1_scaled.png"), labels=True, seed=seed)
    meta = {"width": lay.width, "height": lay.height,
            "cells": {nm: {"cls": c["cls"], "floor": c["floor"],
                           "rep": list(c["poly"].representative_point().coords[0])} for nm, c in lay.cells.items()},
            "links": [list(l) for l in lay.links]}
    with open(os.path.join(folder, "intended.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def write_dataset(root: str, n: int, seed: int = 0, rooms_range=(3, 12), split_frac=(0.6, 0.2, 0.2)) -> list[str]:
    """Write n synthetic samples under root/synthetic/<id>/ plus CubiCasa-style train/val/test.txt."""
    rng = np.random.default_rng(seed)
    folders = []
    for i in range(n):
        n_rooms = int(rng.integers(rooms_range[0], rooms_range[1] + 1))
        floors = 2 if rng.random() < 0.1 else 1
        rel = f"/synthetic/{i:04d}/"
        write_sample(os.path.join(root, rel.strip("/")), seed=seed * 100000 + i, n_rooms=n_rooms, floors=floors)
        folders.append(rel)
    a = int(n * split_frac[0])
    b = a + int(n * split_frac[1])
    for name, part in (("train", folders[:a]), ("val", folders[a:b]), ("test", folders[b:])):
        with open(os.path.join(root, f"{name}.txt"), "w") as fh:
            fh.write("\n".join(part) + "\n")
    return folders
