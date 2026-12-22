"""
Render a CubiCasa-format model.svg to a clean line drawing (walls, door gaps with
swing arcs, optional room labels). Used for the "clean" render style and to make
the synthetic fixtures' F1_scaled.png.
"""
from __future__ import annotations

import math
from xml.dom import minidom

import cairocffi as cairo

from floorgraph.cubicasa import _polygon_of
from floorgraph.schema import NON_NAVIGABLE_CLASSES, cubicasa_to_type
from floorgraph.topology import rect_axes

LABELS = {"hallway": "HALL", "entry": "ENTRY", "bedroom": "BR", "bathroom": "BATH", "kitchen": "KIT",
          "living": "LIVING", "dining": "DINING", "storage": "ST", "garage": "GARAGE", "outdoor": "BALC",
          "stairs": "STAIRS", "elevator": "ELEV", "utility": "UTIL", "room": "ROOM"}


def render_svg(svg_path: str, width: int, height: int, out_png: str, *, max_side: int | None = None,
               labels: bool = False, seed: int = 0) -> tuple[int, int]:
    scale = 1.0
    if max_side:
        scale = max_side / max(width, height)
    W, H = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    ctx = cairo.Context(surf)
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    ctx.scale(scale, scale)

    doc = minidom.parse(svg_path)
    walls, doors, windows, spaces = [], [], [], []
    for g in doc.getElementsByTagName("g"):
        gid, cls = g.getAttribute("id"), g.getAttribute("class")
        poly = None
        if gid in ("Wall", "Railing", "Door", "Window") or cls.startswith("Space "):
            poly = _polygon_of(g)
        if poly is None:
            continue
        if gid in ("Wall", "Railing"):
            walls.append((gid, poly))
        elif gid == "Door":
            doors.append((poly, cls.split()[1:2] == ["None"]))  # "Door None": doorway without a leaf
        elif gid == "Window":
            windows.append(poly)
        elif cls.split()[1:2] and cls.split()[1] not in NON_NAVIGABLE_CLASSES:
            spaces.append((cls.split()[1], poly))

    def path(poly):
        pts = list(poly.exterior.coords)
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.close_path()

    ctx.set_source_rgb(0, 0, 0)
    for gid, w in walls:
        path(w)
        if gid == "Railing":
            ctx.set_line_width(1.5)
            ctx.stroke()
        else:
            ctx.fill()

    for w in windows:
        c, u, n, L, T = rect_axes(w)
        ctx.set_source_rgb(1, 1, 1)
        path(w)
        ctx.fill()
        ctx.set_source_rgb(0, 0, 0)
        ctx.set_line_width(1.2)
        for k in (-0.5, 0.0, 0.5):
            ox, oy = n[0] * T * k, n[1] * T * k
            ctx.move_to(c[0] - u[0] * L / 2 + ox, c[1] - u[1] * L / 2 + oy)
            ctx.line_to(c[0] + u[0] * L / 2 + ox, c[1] + u[1] * L / 2 + oy)
            ctx.stroke()

    for i, (d, no_leaf) in enumerate(doors):
        c, u, n, L, T = rect_axes(d)
        ctx.set_source_rgb(1, 1, 1)
        path(d)
        ctx.fill()
        if no_leaf:  # an open doorway: just the gap, so the image agrees with the "|" label
            continue
        # leaf + quarter arc, hinge and swing side alternate deterministically
        hs = 1 if (i + seed) % 2 == 0 else -1
        ss = 1 if ((i + seed) // 2) % 2 == 0 else -1
        hinge = (c[0] - hs * u[0] * L / 2 + ss * n[0] * T / 2, c[1] - hs * u[1] * L / 2 + ss * n[1] * T / 2)
        tip = (hinge[0] + ss * n[0] * L, hinge[1] + ss * n[1] * L)
        ctx.set_source_rgb(0, 0, 0)
        ctx.set_line_width(1.5)
        ctx.move_to(*hinge)
        ctx.line_to(*tip)
        ctx.stroke()
        a0 = math.atan2(tip[1] - hinge[1], tip[0] - hinge[0])
        a1 = math.atan2(hs * u[1], hs * u[0])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        ctx.set_line_width(0.8)
        if da > 0:
            ctx.arc(hinge[0], hinge[1], L, a0, a0 + da)
        else:
            ctx.arc_negative(hinge[0], hinge[1], L, a0, a0 + da)
        ctx.stroke()

    if labels:
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        for cls, poly in spaces:
            text = LABELS.get(cubicasa_to_type(cls), "ROOM")
            p = poly.representative_point() if not poly.contains(poly.centroid) else poly.centroid
            size = max(9.0, min(16.0, math.sqrt(poly.area) / 8))
            ctx.set_font_size(size)
            xb, yb, tw, th, _, _ = ctx.text_extents(text)
            ctx.move_to(p.x - tw / 2 - xb, p.y - th / 2 - yb)
            ctx.show_text(text)

    surf.write_to_png(out_png)
    return W, H
