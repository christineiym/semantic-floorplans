"""Region grade: merges and splits keep the credit of correctly drawn neighbours."""
import json
import math
import os

from floorgraph.regions import find_regions, grade_regions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def room(rid, typ, box, links):
    x0, y0, x1, y1 = box
    return {"id": rid, "type": typ, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            "sides": [{"dir": "N", "links": links}]}


# kitchen | dining side by side (open between them), bedroom below dining (door), kitchen opens to the outside
GT = {"rooms": [
    room("kitchen_1", "kitchen", (0, 0, 100, 100), ["|dining_1", "exterior"]),
    room("dining_1", "dining", (100, 0, 200, 100), ["|kitchen_1", "bedroom_1"]),
    room("bedroom_1", "bedroom", (100, 100, 200, 200), ["dining_1"]),
]}


def test_identical_answer_scores_one():
    m = grade_regions(GT, GT)
    assert m["region_f1"] == 1 and m["region_edge_f1"] == 1 and m["edge_f1_set"] == 1
    assert m["n_one_to_one"] == 3 and m["n_merge"] == 0 and m["region_type_acc"] == 1


def test_open_plan_merge_keeps_neighbour_credit():
    pred = {"rooms": [
        room("kitchen_1", "kitchen", (0, 0, 200, 100), ["exterior", "bedroom_1"]),
        room("bedroom_1", "bedroom", (100, 100, 200, 200), ["kitchen_1"]),
    ]}
    regs = find_regions(pred, GT)
    merge = [r for r in regs if r["kind"] == "merge"]
    assert len(merge) == 1 and merge[0]["gt"] == ["dining_1", "kitchen_1"] and merge[0]["open"]
    m = grade_regions(pred, GT)
    # official matching pairs the big room with one of the two; the region grade keeps both connections
    assert m["edge_f1_set"] < 1
    assert m["region_edge_f1"] == 1
    assert m["region_recall"] == 1 and m["n_internal_open"] == 1 and m["n_internal_door"] == 0
    assert abs(m["region_type_acc"] - 2 / 3) < 1e-9  # kitchen and bedroom right; dining was called kitchen


def test_merge_across_a_door_is_not_defensible():
    pred = {"rooms": [
        room("kitchen_1", "kitchen", (0, 0, 100, 100), ["|dining_1", "exterior"]),
        room("dining_1", "dining", (100, 0, 200, 150), ["|kitchen_1"]),  # dining swallowed the bedroom
    ]}
    gt = {"rooms": GT["rooms"][:2] + [room("bedroom_1", "bedroom", (100, 100, 200, 150), ["dining_1"])]}
    m = grade_regions(pred, gt)  # sizes chosen so the merged room still matches dining officially (IoU 0.67)
    assert m["n_merge"] == 1 and m["n_merge_open"] == 0 and m["n_internal_door"] == 1
    # the dining-bedroom door is hidden inside the merge: counted as missed (2 of 3 found, nothing extra)
    assert abs(m["region_edge_recall"] - 2 / 3) < 1e-9 and m["region_edge_precision"] == 1
    assert m["region_recall"] == 2 / 3       # no room credit for the bedroom swallowed across a door


def test_one_blob_for_the_whole_flat_scores_poorly():
    gt = {"rooms": [
        room("kitchen_1", "kitchen", (0, 0, 100, 100), ["|dining_1", "bathroom_1"]),
        room("dining_1", "dining", (100, 0, 200, 100), ["|kitchen_1", "bedroom_1"]),
        room("bathroom_1", "bathroom", (0, 100, 100, 200), ["kitchen_1", "entry_1"]),
        room("bedroom_1", "bedroom", (100, 100, 200, 200), ["dining_1", "entry_1"]),
        room("entry_1", "entry", (0, 200, 200, 300), ["bathroom_1", "bedroom_1", "exterior"]),
    ]}
    pred = {"rooms": [room("living_1", "living", (0, 0, 200, 300), ["exterior"])]}
    m = grade_regions(pred, gt)
    assert m["n_merge"] == 1 and m["n_gt_covered"] == 5
    assert m["region_recall"] == 0             # the open kitchen+dining is only a third of the blob: no credit
    assert m["region_edge_recall"] == 0.2      # exterior found; the 4 doors hidden inside are missed


def test_split_room():
    gt = {"rooms": [room("living_1", "living", (0, 0, 200, 100), ["exterior"])]}
    pred = {"rooms": [room("living_1", "living", (0, 0, 100, 100), ["|dining_1", "exterior"]),
                      room("dining_1", "dining", (100, 0, 200, 100), ["|living_1"])]}
    regs = find_regions(pred, gt)
    assert [r["kind"] for r in regs] == ["split"] and regs[0]["open"]
    m = grade_regions(pred, gt)
    assert m["region_edge_f1"] == 1 and m["region_precision"] == 1


def test_far_off_answer_gets_nothing():
    pred = {"rooms": [room("x_1", "kitchen", (500, 500, 600, 600), ["exterior"])]}
    m = grade_regions(pred, GT)
    assert m["region_recall"] == 0 and m["region_edge_f1"] == 0


def test_empty_answer():
    m = grade_regions({"rooms": []}, GT)
    assert m["region_f1"] == 0 and m["region_edge_f1"] == 0 and math.isnan(m["region_type_acc"])


def test_real_ground_truth_against_itself():
    gt_dir = os.path.join(ROOT, "runs", "val", "gt")
    if not os.path.isdir(gt_dir):
        return
    for f in sorted(os.listdir(gt_dir))[:20]:
        if f.endswith(".json") and not f.endswith(".graph.json"):
            t = json.load(open(os.path.join(gt_dir, f)))
            m = grade_regions(t, t)
            assert m["region_f1"] == 1 and m["region_edge_f1"] == 1 and m["edge_f1_set"] == 1, f


def test_partly_open_merge_credits_the_open_part():
    # living | kitchen open-plan, bedroom behind a door; the answer draws all three as one room
    gt = {"rooms": [
        room("living_1", "living", (0, 0, 100, 100), ["|kitchen_1", "bedroom_1", "exterior"]),
        room("kitchen_1", "kitchen", (100, 0, 200, 100), ["|living_1"]),
        room("bedroom_1", "bedroom", (0, 100, 60, 140), ["living_1"]),
    ]}
    pred = {"rooms": [room("living_1", "living", (0, 0, 200, 140), ["exterior"])]}
    m = grade_regions(pred, gt)
    assert m["n_merge"] == 1 and m["n_merge_open"] == 0
    assert abs(m["region_recall"] - 2 / 3) < 1e-9   # living (matched) and kitchen (open to it); not the bedroom
    assert m["region_edge_recall"] == 0.5           # exterior found, the bedroom door hidden inside is missed
