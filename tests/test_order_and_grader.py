import json

import numpy as np
import pytest

from floorgraph.buildlang import task_to_buildlang
from floorgraph.cubicasa import parse_svg
from floorgraph.grader import grade_pair, validate_task
from floorgraph.models import corrupt
from floorgraph.topology import compass, outward_normal_deg

# Corridor y 100..140, x 0..400. Rooms A (0..200) and B (200..400) above it, C and D below it.
# Walls 10 px thick sit between spaces; the corridor's west end opens to the exterior.
# B is open to the corridor (no wall), the rest have doors.
SVG = """<svg><g class="Model"><g class="Floor">
<g class="Space Bedroom"><polygon points="0,0 195,0 195,95 0,95 "/></g>
<g class="Space Kitchen"><polygon points="205,0 400,0 400,100 205,100 "/></g>
<g class="Space HallWay"><polygon points="0,105 400,100 400,140 0,135 "/></g>
<g class="Space Bath"><polygon points="0,145 195,145 195,240 0,240 "/></g>
<g class="Space Bedroom"><polygon points="205,145 400,145 400,240 205,240 "/></g>
<g id="Wall"><polygon points="-10,95 200,95 200,105 -10,105 "/>
  <g id="Door"><polygon points="80,95 120,95 120,105 80,105 "/></g></g>
<g id="Wall"><polygon points="195,-10 205,-10 205,100 195,100 "/></g>
<g id="Wall"><polygon points="-10,135 410,135 410,145 -10,145 "/>
  <g id="Door"><polygon points="60,135 100,135 100,145 60,145 "/></g>
  <g id="Door"><polygon points="300,135 340,135 340,145 300,145 "/></g></g>
<g id="Wall"><polygon points="195,140 205,140 205,250 195,250 "/></g>
<g id="Wall"><polygon points="-10,95 -10,145 -20,145 -20,95 "/>
  <g id="Door"><polygon points="-20,100 -10,100 -10,140 -20,140 "/></g></g>
</g></g></svg>"""


@pytest.fixture
def graph(tmp_path):
    p = tmp_path / "model.svg"
    p.write_text(SVG)
    return parse_svg(str(p), 400, 240, min_open_len=20)


def test_compass():
    assert compass(outward_normal_deg((0, 0), (10, 0))) == "N"     # top edge, travelling east
    assert compass(outward_normal_deg((10, 0), (10, 10))) == "E"
    assert compass(outward_normal_deg((10, 10), (0, 10))) == "S"
    assert compass(outward_normal_deg((0, 10), (0, 0))) == "W"
    assert compass(outward_normal_deg((0, 10), (10, 0))) == "NW"  # diamond's upper-left face


def test_corridor_order(graph):
    hall = graph.node("hallway_1")
    got = [(s.direction, [("|" if c.kind == "open" else "") + c.to for c in s.connections]) for s in hall.sides]
    # clockwise from north: N side west->east, E side, S side east->west, W side
    assert got == [("N", ["bedroom_1", "|kitchen_1"]), ("E", []), ("S", ["bedroom_2", "bathroom_1"]),
                   ("W", ["exterior"])]
    assert graph.node("bedroom_1").sides[2].direction == "S"
    assert graph.node("bedroom_1").polygon[0] == [0.0, 0.0]


def test_buildlang_text(graph):
    bl = task_to_buildlang(graph.to_task(), "t")
    assert "bedroom_1, |kitchen_1;  // N" in bl and "bedroom_2, bathroom_1;  // S" in bl


def test_perfect_and_empty(graph):
    gt = graph.to_task()
    m = grade_pair(validate_task(json.loads(json.dumps(gt)))[0], gt)
    for k in ["room_f1", "type_acc", "edge_f1", "edge_kind_acc", "dir_acc", "order_acc"]:
        assert m[k] == pytest.approx(1.0), k
    e = grade_pair({"rooms": []}, gt)
    assert e["room_f1"] == 0 and e["edge_recall"] == 0 and e["parse_ok"] == 0


def test_renaming_does_not_matter(graph):
    gt = graph.to_task()
    ren = {r["id"]: f"space_{i}" for i, r in enumerate(gt["rooms"])}
    def rn(l):
        bar = l.startswith("|")
        t = l[1:] if bar else l
        return ("|" if bar else "") + ren.get(t, t)
    pred = {"rooms": [{**r, "id": ren[r["id"]], "sides": [{**s, "links": [rn(l) for l in s["links"]]}
                                                          for s in r["sides"]]} for r in gt["rooms"]]}
    m = grade_pair(validate_task(pred)[0], gt)
    assert m["edge_f1"] == pytest.approx(1.0) and m["order_acc"] == pytest.approx(1.0)


def test_one_sided_listing_is_enough(graph):
    gt = graph.to_task()
    pred = json.loads(json.dumps(gt))
    for r in pred["rooms"]:
        if r["id"] != "hallway_1":
            for s in r["sides"]:
                s["links"] = [l for l in s["links"] if l.lstrip("|") != "hallway_1"]
    m = grade_pair(validate_task(pred)[0], gt)
    assert m["edge_f1"] == pytest.approx(1.0)


def test_reversed_order_is_caught(graph):
    gt = graph.to_task()
    pred = json.loads(json.dumps(gt))
    hall = next(r for r in pred["rooms"] if r["id"] == "hallway_1")
    hall["sides"] = hall["sides"][::-1]
    for s in hall["sides"]:
        s["links"] = s["links"][::-1]
    m = grade_pair(validate_task(pred)[0], gt)
    assert m["order_acc"] < 1.0 and m["edge_f1"] == pytest.approx(1.0)


def test_noise_monotone(graph):
    gt = graph.to_task()
    import random
    means = []
    for p in (0.0, 0.2, 0.5, 0.9):
        f1s = [grade_pair(validate_task(corrupt(gt, p, random.Random(s)))[0], gt)["edge_f1"] for s in range(30)]
        means.append(np.nanmean(f1s))
    assert means == sorted(means, reverse=True) and means[0] == 1.0


# ---------------- cut-off answers ----------------
def test_is_cut_off_detects_unclosed_json():
    from floorgraph.grader import is_cut_off
    full = '{"rooms": [{"id": "a", "polygon": [[0,0],[1,0],[1,1]], "sides": [{"dir": "N", "links": ["}"]}]}]}'
    assert not is_cut_off(full)
    assert not is_cut_off("```json\n" + full + "\n```")
    assert is_cut_off(full[:-3])                      # loop stopped by the token cap
    assert is_cut_off('{"rooms": [{"id": "a\\"}"')      # brace inside an escaped string does not close
    assert not is_cut_off("I cannot read this plan.")  # no JSON: unparseable, not cut off
    assert is_cut_off(full, finish_reason="length")


def test_cut_off_answers_get_no_credit_and_go_to_separate_file(tmp_path):
    import json as _json
    import pandas as pd
    from floorgraph.grader import FloorGraphGrader
    gt = {"rooms": [{"id": "a", "type": "bedroom", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
                     "sides": [{"dir": "N", "links": []}, {"dir": "E", "links": []},
                               {"dir": "S", "links": []}, {"dir": "W", "links": []}]}]}
    gp = tmp_path / "gt.json"
    gp.write_text(_json.dumps(gt))
    pd.DataFrame([{"img_index": i, "gt_path": str(gp), "sample_id": f"s{i}", "difficulty": "small",
                   "render_style": "clean"} for i in (0, 1)]).to_csv(tmp_path / "items.csv", index=False)
    good = _json.dumps(gt)
    cut = good[: len(good) - 40]  # first room complete-looking, outer object never closed
    pd.DataFrame([{"id": 0, "raw_response": good}, {"id": 1, "raw_response": cut}]).to_csv(
        tmp_path / "out.csv", index=False)
    res, summ = FloorGraphGrader().grade(str(tmp_path / "out.csv"), str(tmp_path / "items.csv"),
                                         cutoff_csv=str(tmp_path / "cut.csv"))
    res = res.set_index("img_index")
    assert res.loc[0, "cut_off"] == 0 and res.loc[0, "room_f1"] == 1.0
    assert res.loc[1, "cut_off"] == 1 and res.loc[1, "room_f1"] == 0.0 and res.loc[1, "parse_ok"] == 0
    cuts = pd.read_csv(tmp_path / "cut.csv")
    assert list(cuts["img_index"]) == [1] and cuts.loc[0, "raw_response"] == cut
    assert summ.loc[summ["difficulty"] == "all", "cut_off"].iloc[0] == 0.5
