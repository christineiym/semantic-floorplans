"""The parser must recover the connectivity each synthetic layout was built with."""
import json
from collections import Counter

import pytest
from shapely.geometry import Point, Polygon

from floorgraph.cubicasa import parse_sample
from floorgraph.schema import EXTERIOR
from floorgraph.synth import write_sample


def parsed_vs_intended(folder):
    g = parse_sample(folder)
    meta = json.load(open(f"{folder}/intended.json"))
    # map parser node ids to the generator's cell names via a point inside each cell
    name_of = {}
    for cell, info in meta["cells"].items():
        hits = [n.id for n in g.nodes if Polygon(n.polygon).buffer(1).contains(Point(info["rep"]))]
        assert len(hits) == 1, (cell, hits)
        name_of[hits[0]] = cell
    name_of[EXTERIOR] = EXTERIOR
    got = Counter((frozenset((name_of[e.a], name_of[e.b])), e.kind) for e in g.edges)
    want = Counter((frozenset((a, b)), k) for a, b, k in meta["links"])
    return g, got, want


@pytest.mark.parametrize("seed", range(40))
def test_edges_match(tmp_path, seed):
    floors = 2 if seed % 10 == 9 else 1
    write_sample(str(tmp_path), seed=seed, n_rooms=3 + seed % 10, floors=floors)
    g, got, want = parsed_vs_intended(str(tmp_path))
    assert got == want, f"missing={want - got} extra={got - want} warnings={g.warnings}"
    assert len(g.floors) == floors


def test_every_connection_on_a_side(tmp_path):
    write_sample(str(tmp_path), seed=5, n_rooms=8)
    g = parse_sample(str(tmp_path))
    for e in g.edges:
        for here, there in ((e.a, e.b), (e.b, e.a)):
            if here == EXTERIOR:
                continue
            conns = [c for s in g.node(here).sides for c in s.connections if c.edge_id == e.id]
            assert len(conns) == 1 and conns[0].to == there
