"""Tiling (tools/annotator/make_crops.py) and tile scoring (tools/annotator/zoom_report.py)."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from make_crops import boxes  # noqa: E402
from zoom_report import clip_reference, drop_dont_care, strip_exterior  # noqa: E402
from floorgraph.grader import grade_pair  # noqa: E402
from floorgraph.regions import grade_regions  # noqa: E402


def test_boxes_cover_with_overlap():
    W, H = 1000, 600
    bs = boxes(W, H, 2, 3, 0.2)
    assert len(bs) == 6
    xs = sorted({(b[0], b[2]) for b in bs})
    assert xs[0][0] == 0 and xs[-1][1] == W
    for (a0, a1), (b0, b1) in zip(xs, xs[1:]):
        assert b0 < a1  # neighbours overlap
        assert (a1 - b0) == pytest.approx(0.2 * (a1 - a0), abs=1)
    assert boxes(W, H, 1, 1, 0.2) == [(0, 0, W, H)]


# two rooms side by side with a door between them, and a door outside; plan 1000 x 500 px
ED = {"rooms": [{"uid": "a", "type": "bedroom", "polygon": [[0, 0], [500, 0], [500, 1000], [0, 1000]]},
                {"uid": "b", "type": "kitchen", "polygon": [[500, 0], [1000, 0], [1000, 1000], [500, 1000]]}],
      "connections": [{"a": "a", "b": "b", "kind": "door", "pos": [500, 500]},
                      {"a": "a", "b": "exterior", "kind": "door", "pos": [0, 500]}]}


def test_clip_keeps_whole_and_mostly_inside_rooms():
    gt, dc = clip_reference(ED, 1000, 500, (0, 0, 800, 500))  # b is 60% inside
    assert {r["id"] for r in gt["rooms"]} == {"a", "b"}
    links = [l for r in gt["rooms"] for s in r["sides"] for l in s["links"]]
    assert "exterior" not in links and "b" in links  # outside links dropped, the door kept
    assert not dc


def test_clip_small_piece_is_dont_care():
    gt, dc = clip_reference(ED, 1000, 500, (0, 0, 600, 500))  # b only 20% inside
    assert [r["id"] for r in gt["rooms"]] == ["a"]
    assert len(dc) == 1
    # an answer drawing that sliver is ignored, not counted as an extra room
    pred = {"rooms": [dict(gt["rooms"][0], id="x"),
                      {"id": "y", "type": "kitchen", "polygon": [[840, 0], [1000, 0], [1000, 1000], [840, 1000]],
                       "sides": [{"dir": d, "links": []} for d in "NESW"]}]}
    pred, n = drop_dont_care(pred, dc)
    assert n == 1 and [r["id"] for r in pred["rooms"]] == ["x"]
    assert grade_pair(pred, gt)["room_f1"] == 1.0


def test_oracle_on_real_plan_scores_one():
    import pandas as pd
    from PIL import Image
    from convert import from_task
    items = os.path.join(ROOT, "runs", "test", "items.csv")
    if not os.path.exists(items):
        pytest.skip("no test split")
    it = pd.read_csv(items).drop_duplicates("img_index")
    row = it[it.difficulty == "large"].iloc[0]
    W, H = Image.open(row.image_path).size
    ed = from_task(json.load(open(row.gt_path)), W, H)
    for b in boxes(W, H, 2, 2, 0.15):
        gt, _ = clip_reference(ed, W, H, b)
        gt = strip_exterior(gt)
        if gt["rooms"]:
            assert grade_regions(gt, gt)["region_f1"] == 1.0
