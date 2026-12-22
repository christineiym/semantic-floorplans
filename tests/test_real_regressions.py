"""Regression tests built from snippets of real CubiCasa5K annotations.

Each test names the sample it came from. CubiCasa5K is CC BY-NC 4.0
(Kalervo et al. 2019); the snippets are a few coordinates, kept for testing.
"""
from shapely.geometry import Polygon

from floorgraph.topology import clean_polygon

# high_quality/3529, "Space LivingRoom": a valid outline with a 0.05 px slit
# (x 505.46..505.51) and a back-tracking spike near x=506. Dropping collinear
# vertices after simplification used to leave a self-intersecting ring, and
# parse_svg then crashed in a shapely intersection (GEOS TopologyException).
SLIT_ROOM = [
    (1112.73, 726.49), (515.59, 726.49), (515.59, 620.53), (505.51, 620.53), (505.51, 726.49),
    (505.46, 726.49), (505.46, 523.27), (505.91, 523.27), (505.91, 512.27), (505.46, 512.27),
    (506.15, 424.00), (506.15, 504.90), (558.31, 504.90), (558.31, 215.04), (1112.73, 215.04),
]


def test_clean_polygon_stays_valid_on_slit_outline():
    raw = Polygon(SLIT_ROOM)
    assert raw.is_valid
    cleaned = clean_polygon(raw)
    assert cleaned is not None
    assert cleaned.is_valid
    # cleanup must not lose the room: the slit and spike are slivers
    assert cleaned.area > 0.95 * raw.area
    # still clockwise on screen (positive shoelace area in y-down pixel coords)
    xs, ys = zip(*cleaned.exterior.coords)
    shoelace = sum(xs[i] * ys[i + 1] - xs[i + 1] * ys[i] for i in range(len(xs) - 1))
    assert shoelace > 0


# Pattern seen in high_quality_architectural/6594 (kitchen_1): two north-facing
# sides, the upper one skewed 0.1 degrees by the annotation. Side 0 used to be
# the lower, exactly-north side; near-ties now go to the topmost side, as the
# README convention says.
def test_side0_near_tie_goes_to_topmost():
    from floorgraph.topology import build_sides
    # L-shaped room, clockwise on screen (y down). Upper north side rises 0.3 px over 180 px.
    room = Polygon([(0, 200), (100, 200), (100, 0.3), (280, 0), (280, 400), (0, 400)])
    room = clean_polygon(room, simplify_tol=0)
    sides = build_sides(room)
    assert min(sides[0].p0[1], sides[0].p1[1]) < 1, sides[0]


# Undefined spaces in real sheets are often obstacles drawn as spaces: kitchen
# islands and low walls nested inside a kitchen or living room (e.g.
# high_quality_architectural/5926), and shafts or chimneys with no opening.
# They should not become nodes. A small Undefined room that has a door stays.
OBSTACLE_SVG = """<svg><g class="Model"><g class="Floor">
<g class="Space Kitchen"><polygon points="0,0 300,0 300,200 0,200 "/></g>
<g class="Space Undefined"><polygon points="100,80 160,80 160,100 100,100 "/></g>
<g class="Space Bedroom"><polygon points="310,0 600,0 600,200 310,200 "/></g>
<g class="Space Undefined"><polygon points="610,0 625,0 625,15 610,15 "/></g>
<g class="Space Undefined"><polygon points="610,25 660,25 660,75 610,75 "/></g>
<g id="Wall" class="Wall"><polygon points="300,-10 310,-10 310,210 300,210 "/>
  <g id="Door"><polygon points="300,80 310,80 310,120 300,120 "/></g></g>
<g id="Wall" class="Wall"><polygon points="600,-10 610,-10 610,210 600,210 "/>
  <g id="Door"><polygon points="600,35 610,35 610,65 600,65 "/></g></g>
</g></g></svg>"""


def test_undefined_obstacles_are_dropped(tmp_path):
    from floorgraph.cubicasa import parse_svg
    p = tmp_path / "model.svg"
    p.write_text(OBSTACLE_SVG)
    g = parse_svg(str(p), 700, 220)
    classes = sorted(n.cubicasa_class for n in g.nodes)
    # island inside the kitchen and the 15x15 shaft are gone; the closet with a door stays
    assert classes == ["Bedroom", "Kitchen", "Undefined"], classes
    assert any("nested inside a Kitchen" in w for w in g.warnings)
    assert any("dropped isolated Undefined" in w for w in g.warnings)
    # names stay contiguous after the rebuild, and every edge endpoint exists
    ids = {n.id for n in g.nodes}
    assert "unknown_1" in ids and "unknown_2" not in ids  # Undefined -> "unknown"
    assert all(e.a in ids | {"exterior"} and e.b in ids | {"exterior"} for e in g.edges)


# high_quality_architectural/10723: a 38 px thick wall with a 38 x 38 door. The
# door's own long axis is a coin flip, and the probes went along the wall: the
# door "touched no room" and was dropped. The parent Wall's axis decides now.
SQUARE_DOOR_SVG = """<svg><g class="Model"><g class="Floor">
<g class="Space UserDefined"><polygon points="325,700 1255,700 1255,976 325,976 "/></g>
<g class="Space Outdoor"><polygon points="362,1014 523,1014 523,1343 362,1343 "/></g>
<g id="Wall" class="Wall External"><polygon points="363.09,1014.16 1296.47,1014.16 1255.47,976.16 325.09,976.16 "/>
  <g id="Door" class="Door Swing Beside"><polygon points="476.46,1014.16 514.16,1014.16 514.16,976.16 476.46,976.16 "/></g></g>
</g></g></svg>"""


def test_square_door_uses_parent_wall_axis(tmp_path):
    from floorgraph.cubicasa import parse_svg
    p = tmp_path / "model.svg"
    p.write_text(SQUARE_DOOR_SVG)
    g = parse_svg(str(p), 1400, 1400)
    doors = [e for e in g.edges if e.kind == "door"]
    assert len(doors) == 1, g.warnings
    assert {doors[0].a, doors[0].b} == {"room_1", "outdoor_1"}
