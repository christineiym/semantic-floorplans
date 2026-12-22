"""Behaviour agreed at Checkpoint A (2026-12-22): door handling, room types, the
"unknown" type with model confidence, and sample exclusions."""
import math

import pytest

from floorgraph.cubicasa import parse_svg
from floorgraph.grader import grade_pair, room_records, validate_task
from floorgraph.prompts import SYSTEM_PROMPT
from floorgraph.schema import EXTERIOR, OPEN, DOOR, VISUAL_TYPES, cubicasa_to_type

# Kitchen | Bedroom side by side, both inside an external wall on the south.
#   door 1: kitchen-bedroom, "Door None" (no leaf)       -> open edge
#   door 2: kitchen south, in the external wall           -> exterior door
#   door 3: bedroom east, in an interior wall, nothing beyond it -> dropped (unannotated room)
SVG = """<svg><g class="Model"><g class="Floor">
<g class="Space Kitchen"><polygon points="0,0 200,0 200,200 0,200 "/></g>
<g class="Space Bedroom"><polygon points="210,0 400,0 400,200 210,200 "/></g>
<g id="Wall" class="Wall"><polygon points="200,-10 210,-10 210,210 200,210 "/>
  <g id="Door" class="Door None Beside"><polygon points="200,80 210,80 210,120 200,120 "/></g></g>
<g id="Wall" class="Wall External"><polygon points="-10,200 410,200 410,210 -10,210 "/>
  <g id="Door" class="Door Swing Beside"><polygon points="80,200 120,200 120,210 80,210 "/></g></g>
<g id="Wall" class="Wall"><polygon points="400,-10 410,-10 410,200 400,200 "/>
  <g id="Door" class="Door Swing Beside"><polygon points="400,80 410,80 410,120 400,120 "/></g></g>
</g></g></svg>"""


@pytest.fixture
def g(tmp_path):
    p = tmp_path / "model.svg"
    p.write_text(SVG)
    return parse_svg(str(p), 420, 220)


def test_leafless_doorway_is_open(g):
    kb = [e for e in g.edges if {e.a, e.b} == {"kitchen_1", "bedroom_1"}]
    assert [e.kind for e in kb] == [OPEN]


def test_exterior_door_only_in_external_wall(g):
    ext = [e for e in g.edges if EXTERIOR in (e.a, e.b)]
    assert [(e.kind, {e.a, e.b} - {EXTERIOR}) for e in ext] == [(DOOR, {"kitchen_1"})]
    assert any("not in an external wall; dropped" in w for w in g.warnings)


def test_keep_option_restores_old_behaviour(tmp_path):
    p = tmp_path / "model.svg"
    p.write_text(SVG)
    g = parse_svg(str(p), 420, 220, drop_unannotated_exterior=False)
    assert sum(EXTERIOR in (e.a, e.b) for e in g.edges) == 2


def test_class_mappings():
    assert cubicasa_to_type("Den") == "living"
    assert cubicasa_to_type("Alcove") == "bedroom"
    assert cubicasa_to_type("Attic") == "storage"
    assert cubicasa_to_type("Basement") == "storage"
    assert cubicasa_to_type("Garbage") == "utility"
    assert cubicasa_to_type("Undefined") == "unknown"
    assert cubicasa_to_type("UserDefined") == "room"


def test_prompt_offers_visual_types_only():
    assert "unknown" not in VISUAL_TYPES
    assert "type_confidence" in SYSTEM_PROMPT
    assert "unknown" not in SYSTEM_PROMPT


def _room(rid, typ, x0, conf=None):
    r = {"id": rid, "type": typ, "polygon": [[x0, 0], [x0 + 100, 0], [x0 + 100, 100], [x0, 100]],
         "sides": [{"dir": d, "links": []} for d in ("N", "E", "S", "W")]}
    if conf is not None:
        r["type_confidence"] = conf
    return r


GT = {"rooms": [_room("kitchen_1", "kitchen", 0), _room("bedroom_1", "bedroom", 200),
                _room("unknown_1", "unknown", 400)]}


def test_unknown_skipped_in_type_acc_and_visual_answer_recorded():
    pred, _ = validate_task({"rooms": [_room("a", "kitchen", 0, 0.9), _room("b", "living", 200, 0.6),
                                       _room("c", "hallway", 400, 0.7)]})
    m = grade_pair(pred, GT)
    assert m["type_acc"] == 0.5                      # kitchen right, bedroom wrong; unknown not scored
    assert m["n_unknown_matched"] == 1
    assert math.isclose(m["type_brier"], ((0.9 - 1) ** 2 + (0.6 - 0) ** 2) / 2)
    assert math.isclose(m["type_conf_mean"], 0.75)
    assert m["type_conf_coverage"] == 1.0
    recs = {r["gt_id"]: r for r in room_records(pred, GT)}
    assert recs["unknown_1"]["pred_type"] == "hallway" and recs["unknown_1"]["type_confidence"] == 0.7


def test_confidence_parsing():
    pred, _ = validate_task({"rooms": [_room("a", "kitchen", 0, "0.85"), _room("b", "bedroom", 200, "high"),
                                       _room("c", "hallway", 400, 85)]})
    assert [r["type_confidence"] for r in pred["rooms"]] == [0.85, None, None]
    m = grade_pair(pred, GT)
    assert math.isclose(m["type_conf_coverage"], 1 / 3)


def test_oracle_scores_perfectly_with_unknown_rooms():
    import random
    from floorgraph.models import corrupt
    pred, _ = validate_task(corrupt(GT, 0.0, random.Random(0)))
    m = grade_pair(pred, GT)
    assert m["type_acc"] == 1.0 and m["type_brier"] == 0.0


def test_generator_excludes_samples(tmp_path):
    from floorgraph.generator import CubiCasaGenerator
    from floorgraph.synth import write_dataset
    write_dataset(str(tmp_path), 6, seed=0)
    with open(tmp_path / "test.txt") as fh:
        first = fh.read().splitlines()[0].strip()
    gen = CubiCasaGenerator(str(tmp_path), split="test", exclude=[first], verbose=False)
    assert (first, "excluded") in gen.skipped
    assert first not in gen.graphs
