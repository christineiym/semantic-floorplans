"""
Overlay a FloorGraph on its floor plan image, for checking the parser by eye:
room polygons (tinted), each room's side 0 drawn thick, room ids, and edges drawn
room -> opening -> room (solid = door, dashed = open, red = exterior).

    python -m floorgraph.viz /data/cubicasa5k/high_quality/1234 out.png
"""
from __future__ import annotations

import colorsys
import os
import sys

import cairocffi as cairo
from shapely.geometry import Polygon

from floorgraph.cubicasa import parse_sample
from floorgraph.schema import FloorGraph, EXTERIOR, OPEN


def overlay(graph: FloorGraph, image_png: str, out_png: str):
    base = cairo.ImageSurface.create_from_png(image_png)
    sx, sy = base.get_width() / graph.width, base.get_height() / graph.height
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, base.get_width(), base.get_height())
    ctx = cairo.Context(surf)
    ctx.set_source_surface(base)
    ctx.paint()
    ctx.scale(sx, sy)
    cents = {}
    for i, n in enumerate(graph.nodes):
        r, g, b = colorsys.hsv_to_rgb((i * 0.61) % 1, 0.55, 0.95)
        pts = n.polygon
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.set_source_rgba(r, g, b, 0.35)
        ctx.fill_preserve()
        ctx.set_source_rgba(r * 0.6, g * 0.6, b * 0.6, 0.9)
        ctx.set_line_width(1.5)
        ctx.stroke()
        s0 = n.sides[0]
        ctx.set_line_width(5)
        ctx.move_to(*s0.p0)
        ctx.line_to(*s0.p1)
        ctx.stroke()
        c = Polygon(pts).representative_point()
        cents[n.id] = (c.x, c.y)
    for e in graph.edges:
        for end in (e.a, e.b):
            if end == EXTERIOR:
                continue
            ctx.set_source_rgba(0.85, 0.1, 0.1, 0.9) if EXTERIOR in (e.a, e.b) else ctx.set_source_rgba(0.1, 0.2, 0.8, 0.9)
            ctx.set_line_width(2)
            ctx.set_dash([6, 4] if e.kind == OPEN else [])
            ctx.move_to(*cents[end])
            ctx.line_to(*e.position)
            ctx.stroke()
        ctx.set_dash([])
        ctx.arc(e.position[0], e.position[1], 4, 0, 6.3)
        ctx.fill()
    ctx.set_source_rgb(0, 0, 0)
    ctx.set_font_size(12 / sx)
    for nid, (x, y) in cents.items():
        ctx.move_to(x - 20, y - 6)
        ctx.show_text(nid)
    surf.write_to_png(out_png)


if __name__ == "__main__":
    folder, out = sys.argv[1], sys.argv[2]
    overlay(parse_sample(folder), os.path.join(folder, "F1_scaled.png"), out)
