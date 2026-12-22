"""
Geometry helpers: polygon cleanup, clockwise sides with compass directions,
and assigning openings to sides.

Image coordinates are y-down. A ring with positive shoelace area in raw (x, y)
pixel coordinates runs clockwise on screen, which is what shapely's
orient(sign=1.0) produces when it is fed raw pixel coordinates.
"""
from __future__ import annotations

import math
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.geometry.polygon import orient

from floorgraph.schema import DIRECTIONS, Side


def clean_polygon(poly, simplify_tol: float = 2.0, collinear_deg: float = 8.0, open_px: float = 2.0) -> Polygon | None:
    """Make valid, keep the largest part, remove slivers, simplify, orient clockwise-on-screen,
    drop collinear vertices and spike tips.

    `open_px`: a morphological opening (shrink, then grow back with square corners) removes
    slivers narrower than 2 * open_px. Real annotations have doubled edges a fraction of a pixel
    apart; when the ring starts at such a sliver's tip, simplification cannot drop it (it keeps
    a ring's first point) and the room gets a fake side.
    """
    if poly is None or poly.is_empty:
        return None
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    if poly.is_empty or poly.area < 1:
        return None
    poly = Polygon(poly.exterior)  # rooms are treated as hole-free for side ordering
    if open_px > 0:
        opened = poly.buffer(-open_px, join_style=2).buffer(open_px, join_style=2)
        if isinstance(opened, MultiPolygon):
            opened = max(opened.geoms, key=lambda g: g.area)
        if opened.is_empty or opened.area < 0.2 * poly.area:
            return None  # the whole space is a sliver (seen: 1 px wide triangles annotated as spaces)
        if opened.area > 0.8 * poly.area:
            poly = Polygon(opened.exterior)
    if simplify_tol > 0:
        simplified = poly.simplify(simplify_tol, preserve_topology=True)
        if simplified.is_valid and not simplified.is_empty and simplified.area > 0.5 * poly.area:
            poly = simplified
    out = _oriented_without_collinear(poly, collinear_deg)
    if out is None or not out.is_valid:
        # Dropping vertices can make a ring cross itself when the outline has a
        # sliver slit or spike (seen in real CubiCasa annotations). Remove the
        # slivers with buffer(0) and try again; if that still fails, keep the
        # oriented outline with its collinear vertices.
        repaired = poly.buffer(0)
        if isinstance(repaired, MultiPolygon):
            repaired = max(repaired.geoms, key=lambda g: g.area)
        if not repaired.is_empty and repaired.area > 0.5 * poly.area:
            poly = Polygon(repaired.exterior)
        out = _oriented_without_collinear(poly, collinear_deg)
        if out is None or not out.is_valid:
            out = orient(poly, sign=1.0)
            if not out.is_valid:
                return None
    return out


def _oriented_without_collinear(poly: Polygon, collinear_deg: float) -> Polygon | None:
    pts = list(orient(poly, sign=1.0).exterior.coords)[:-1]
    pts = _drop_collinear(pts, collinear_deg)
    if len(pts) < 3:
        return None
    return Polygon(pts)


def _drop_collinear(pts, deg):
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            v1 = (b[0] - a[0], b[1] - a[1])
            v2 = (c[0] - b[0], c[1] - b[1])
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 < 1e-6 or n2 < 1e-6:
                pts.pop(i)
                changed = True
                break
            cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
            turn = math.degrees(math.acos(cos))
            if turn < deg or turn > 180 - deg:  # straight on, or a spike that doubles back
                pts.pop(i)
                changed = True
                break
    return pts


def outward_normal_deg(p0, p1) -> float:
    """Outward normal of a clockwise-on-screen edge, in degrees clockwise from north (image up)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    nx, ny = dy, -dx                      # rotate travel direction to the outside
    return math.degrees(math.atan2(nx, -ny)) % 360.0


def compass(deg: float) -> str:
    return DIRECTIONS[int(((deg % 360) + 22.5) // 45) % 8]


def angular_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


def compass_diff(a: str, b: str) -> int:
    """Number of 45-degree steps between two compass labels (0..4)."""
    i, j = DIRECTIONS.index(a), DIRECTIONS.index(b)
    d = abs(i - j) % 8
    return min(d, 8 - d)


NORTH_TIE_DEG = 3.0  # sides this close to the most north-facing one are tied; tie-break: topmost, then leftmost


def build_sides(poly: Polygon) -> list[Side]:
    """Split a clockwise polygon into sides, rotated so side 0 is the most north-facing
    (ties: topmost, then leftmost)."""
    pts = list(poly.exterior.coords)[:-1]
    raw = []
    for i in range(len(pts)):
        p0, p1 = pts[i], pts[(i + 1) % len(pts)]
        deg = outward_normal_deg(p0, p1)
        raw.append((p0, p1, deg))

    # Sides within `NORTH_TIE_DEG` of the most north-facing one count as tied, so
    # a fraction-of-a-degree annotation skew can't beat the topmost-side rule.
    best = min(angular_diff(deg, 0.0) for _, _, deg in raw)
    tied = [i for i, (_, _, deg) in enumerate(raw) if angular_diff(deg, 0.0) <= best + NORTH_TIE_DEG]

    def start_key(i):
        p0, p1, deg = raw[i]
        return (round(min(p0[1], p1[1]), 1), round(min(p0[0], p1[0]), 1), angular_diff(deg, 0.0))

    start = min(tied, key=start_key)
    raw = raw[start:] + raw[:start]
    return [Side([float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])], compass(deg), round(deg, 1))
            for p0, p1, deg in raw]


def project_on_segment(p, a, b) -> tuple[float, float]:
    """Return (distance, t) of point p to segment ab, t in [0, 1]."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(p[0] - ax, p[1] - ay), 0.0
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    qx, qy = ax + t * dx, ay + t * dy
    return math.hypot(p[0] - qx, p[1] - qy), t


def nearest_side(sides: list[Side], p) -> tuple[int, float]:
    best = (float("inf"), 0, 0.0)
    for i, s in enumerate(sides):
        d, t = project_on_segment(p, s.p0, s.p1)
        if d < best[0] - 1e-9:
            best = (d, i, t)
    return best[1], best[2]


def rect_axes(poly: Polygon):
    """For a (near-)rectangular opening polygon: center, unit long axis, unit normal, length, thickness."""
    mrr = poly.minimum_rotated_rectangle
    c = list(mrr.exterior.coords)[:4]
    e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1])
    e2 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
    l1, l2 = math.hypot(*e1), math.hypot(*e2)
    if l1 >= l2:
        long_v, long_l, short_l = e1, l1, l2
    else:
        long_v, long_l, short_l = e2, l2, l1
    if long_l == 0:
        return (poly.centroid.x, poly.centroid.y), (1.0, 0.0), (0.0, 1.0), 0.0, 0.0
    u = (long_v[0] / long_l, long_v[1] / long_l)
    n = (-u[1], u[0])
    ctr = mrr.centroid
    return (ctr.x, ctr.y), u, n, long_l, short_l


def point(p) -> Point:
    return Point(p[0], p[1])
