"""Phase 3: SVG-level augmentation, export-train and SFT targets."""
import json
import os
from collections import Counter

import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

from floorgraph.augment import TRANSFORMS, transform_svg
from floorgraph.cubicasa import image_size, parse_sample, parse_svg
from floorgraph.schema import DIRECTIONS, EXTERIOR
from floorgraph.synth import write_dataset

STEPS = {"r90": 2, "r180": 4, "r270": 6}  # compass steps of 45 degrees, clockwise


def _dir_map(kind, d):
    i = DIRECTIONS.index(d)
    return DIRECTIONS[(8 - i) % 8] if kind == "mx" else DIRECTIONS[(i + STEPS[kind]) % 8]


def _cyclic_equal(a, b):
    return len(a) == len(b) and (not a or any(a == b[k:] + b[:k] for k in range(len(b))))


@pytest.fixture(scope="module")
def synth_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    write_dataset(str(root), 8, seed=3)
    return str(root)


@pytest.mark.parametrize("kind", list(TRANSFORMS))
def test_augmented_graph_is_the_transformed_graph(synth_root, tmp_path, kind):
    fn = TRANSFORMS[kind][0]
    with open(os.path.join(synth_root, "test.txt")) as fh:
        rels = [l.strip() for l in fh.read().splitlines() if l.strip()][:4]
    for rel in rels:
        folder = os.path.join(synth_root, rel.strip("/"))
        g0 = parse_sample(folder)
        W, H = image_size(os.path.join(folder, "F1_scaled.png"))
        dst = str(tmp_path / f"{kind}.svg")
        W2, H2 = transform_svg(os.path.join(folder, "model.svg"), dst, W, H, kind)
        g1 = parse_svg(dst, W2, H2)
        assert len(g1.nodes) == len(g0.nodes)
        # room correspondence: the transformed representative point lands in exactly one new room
        corr = {EXTERIOR: EXTERIOR}
        for n in g0.nodes:
            p = Polygon(n.polygon).representative_point()
            q = Point(*fn(p.x, p.y, W, H))
            hits = [m for m in g1.nodes if Polygon(m.polygon).contains(q)]
            assert len(hits) == 1 and hits[0].type == n.type
            corr[n.id] = hits[0].id
        e0 = Counter((frozenset((corr[e.a], corr[e.b])), e.kind) for e in g0.edges)
        e1 = Counter((frozenset((e.a, e.b)), e.kind) for e in g1.edges)
        assert e0 == e1
        by1 = {m.id: m for m in g1.nodes}
        for n in g0.nodes:
            m = by1[corr[n.id]]
            assert Counter(_dir_map(kind, s.direction) for s in n.sides) == Counter(s.direction for s in m.sides)
            seq0 = [corr[c.to] for s in n.sides for c in s.connections]
            seq1 = [c.to for s in m.sides for c in s.connections]
            if kind == "mx":
                seq0 = seq0[::-1]  # mirroring reverses clockwise order
            assert _cyclic_equal(seq0, seq1), (rel, n.id, seq0, seq1)


def test_export_train_and_sft(synth_root, tmp_path):
    from floorgraph.export import export_train
    from floorgraph.sft import export_sft
    out = tmp_path / "train"
    df = export_train(synth_root, "train", str(out), limit=3, workers=2, verbose=False)
    generate_columns = ["img_index", "base_filename", "difficulty", "render_style", "max_side", "split", "sample_id",
                        "reused_sample", "image_path", "gt_path", "n_rooms", "n_edges", "n_floors", "room_id",
                        "room_type", "polygon", "sides"]
    assert set(generate_columns) <= set(df.columns) and "augment" in df.columns
    imgs = df.drop_duplicates("img_index")
    assert len(imgs) == 3 * 5 * 2
    assert Counter(imgs.augment) == Counter({a: 6 for a in ["id", "r90", "r180", "r270", "mx"]})
    for p in imgs.image_path:
        assert os.path.exists(p)
    # rotated originals have swapped image dimensions
    from PIL import Image
    a = imgs[(imgs.augment == "id") & (imgs.render_style == "original")].iloc[0]
    b = imgs[(imgs.sample_id == a.sample_id) & (imgs.augment == "r90") & (imgs.render_style == "original")].iloc[0]
    assert Image.open(a.image_path).size == Image.open(b.image_path).size[::-1]
    n = export_sft(str(out / "items.csv"), str(out / "sft.jsonl"))
    assert n == 30
    rec = json.loads(open(out / "sft.jsonl").readline())
    target = json.loads(rec["messages"][2]["content"])
    assert all("type_confidence" in r for r in target["rooms"])


def test_sft_target_relabels_unknown_rooms():
    from floorgraph.sft import sft_target
    task = {"rooms": [
        {"id": "room_1", "type": "room", "polygon": [[0, 0], [1, 0], [1, 1]], "sides": [{"dir": "N", "links": ["unknown_1"]}]},
        {"id": "unknown_1", "type": "unknown", "polygon": [[0, 0], [1, 0], [1, 1]],
         "sides": [{"dir": "N", "links": ["room_1", "|kitchen_1"]}]},
        {"id": "kitchen_1", "type": "kitchen", "polygon": [[0, 0], [1, 0], [1, 1]], "sides": [{"dir": "S", "links": ["|unknown_1"]}]},
    ]}
    t = sft_target(task)
    assert [(r["id"], r["type"], r["type_confidence"]) for r in t["rooms"]] == \
        [("room_1", "room", 1.0), ("room_2", "room", 0.3), ("kitchen_1", "kitchen", 1.0)]
    assert t["rooms"][0]["sides"][0]["links"] == ["room_2"]
    assert t["rooms"][2]["sides"][0]["links"] == ["|room_2"]
    assert "unknown" not in json.dumps(t)
