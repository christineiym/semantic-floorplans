"""The correction tool's conversions: ground truth -> editable -> ground truth must give the same graph."""
import glob
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
from convert import EXTERIOR, from_task, strip_json, to_task  # noqa: E402
from floorgraph.grader import grade_pair  # noqa: E402

# Two rooms side by side sharing a wall (x = 500), a door between them, and a front door on room b.
TWO_ROOMS = {"rooms": [
    {"id": "bedroom_1", "type": "bedroom", "polygon": [[100, 100], [490, 100], [490, 500], [100, 500]],
     "sides": [{"dir": "N", "links": []}, {"dir": "E", "links": ["living_1"]}, {"dir": "S", "links": []},
               {"dir": "W", "links": []}]},
    {"id": "living_1", "type": "living", "polygon": [[510, 100], [900, 100], [900, 500], [510, 500]],
     "sides": [{"dir": "N", "links": []}, {"dir": "E", "links": []}, {"dir": "S", "links": ["exterior"]},
               {"dir": "W", "links": ["bedroom_1"]}]},
]}


def _same(task, gt):
    m = grade_pair(task, gt)
    assert m["room_f1"] == 1 and m["edge_f1"] == 1 and m["edge_kind_acc"] == 1 and m["side_count_abs_err"] == 0
    assert m["dir_acc"] == 1


def test_round_trip_simple():
    ed = from_task(TWO_ROOMS, 1000, 1000)
    assert len(ed["rooms"]) == 2 and len(ed["connections"]) == 2  # the door listed from both rooms counts once
    task, warnings = to_task(ed, 1000, 1000)
    assert warnings == []
    _same(task, TWO_ROOMS)


def test_counter_clockwise_outline_is_fixed():
    ed = from_task(TWO_ROOMS, 1000, 1000)
    ed["rooms"][0]["polygon"] = ed["rooms"][0]["polygon"][::-1]  # drawn the other way round
    task, _ = to_task(ed, 1000, 1000)
    _same(task, TWO_ROOMS)


def test_open_connection_and_warnings():
    ed = from_task(TWO_ROOMS, 1000, 1000)
    for c in ed["connections"]:
        if c["b"] != EXTERIOR:
            c["kind"] = "open"
    ed["rooms"].append({"uid": "r9", "type": "storage", "polygon": [[0, 0], [10, 0]]})
    task, warnings = to_task(ed, 1000, 1000)
    links = [l for r in task["rooms"] for s in r["sides"] for l in s["links"]]
    assert "|living_1" in links and "|bedroom_1" in links
    assert any("fewer than 3 points" in w for w in warnings)


def test_strip_json_handles_fences_and_bare_lists():
    assert strip_json('```json\n{"rooms": []}\n```') == {"rooms": []}
    assert strip_json('[{"id": "a"}]') == {"rooms": [{"id": "a"}]}
    assert strip_json("no json here") is None


@pytest.mark.skipif(not glob.glob(os.path.join(ROOT, "runs", "val", "gt", "*.json")), reason="benchmark files not built")
def test_round_trip_real_ground_truth():
    from PIL import Image
    files = sorted(glob.glob(os.path.join(ROOT, "runs", "val", "gt", "*[0-9].json")))
    exact = 0
    for f in files:
        idx = int(os.path.basename(f)[:5])
        W, H = Image.open(os.path.join(ROOT, "runs", "val", "images", f"{idx:05d}.png")).size
        gt = json.load(open(f))
        task, _ = to_task(from_task(gt, W, H), W, H)
        m = grade_pair(task, gt)
        assert m["room_f1"] == 1 and m["edge_f1"] == 1 and m["edge_kind_acc"] == 1 and m["side_count_abs_err"] == 0
        exact += (m["dir_acc"] != m["dir_acc"] or m["dir_acc"] == 1)
    assert exact >= len(files) - 2  # one plan (both styles) puts one connection on a neighbouring side
