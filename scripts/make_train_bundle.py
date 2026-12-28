"""Build the GPU training package: a small code archive and a large data archive, both unpacked inside
the folder that already holds the probe (its .venv and models/ are reused).

    python scripts/make_train_bundle.py --out dist

Writes:
  dist/floorplan_code.tar.gz   transfer/gpu/* + LICENSE + NOTICE (archive root = the folder's contents)
  dist/floorplan_data.tar      data/train (records + images), data/val (records, items, images),
                               data/test (items, images), data/prompts.json, data/MANIFEST.json
Image paths in the records are rewritten relative to their JSONL; ground truth stays here for grading.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import tarfile
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def add_bytes(tf, name, data: bytes):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode = len(data), int(time.time()), 0o644
    tf.addfile(ti, io.BytesIO(data))


def sft_records(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "dist"))
    ap.add_argument("--train", default=os.path.join(ROOT, "runs/train/sft.jsonl"))
    ap.add_argument("--val", default=os.path.join(ROOT, "runs/val"))
    ap.add_argument("--test", default=os.path.join(ROOT, "runs/test"))
    ap.add_argument("--code-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    code = os.path.join(a.out, "floorplan_code.tar.gz")
    src = os.path.join(ROOT, "transfer", "gpu")
    with tarfile.open(code, "w:gz") as tf:
        for f in sorted(os.listdir(src)):
            p = os.path.join(src, f)
            if os.path.isfile(p) and not f.endswith(".pyc"):
                tf.add(p, arcname=f)
        for f in ["LICENSE", "NOTICE"]:
            tf.add(os.path.join(ROOT, f), arcname=f)
    print("wrote", code, f"{os.path.getsize(code) / 1024:.0f} KB")
    if a.code_only:
        return

    data = os.path.join(a.out, "floorplan_data.tar")
    manifest = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}
    with tarfile.open(data, "w") as tf:
        def records(split, recs):
            lines, imgs = [], []
            for r in recs:
                src_img = r["images"][0]
                name = f"images/{os.path.basename(src_img)}"
                imgs.append((src_img, f"data/{split}/{name}"))
                lines.append(json.dumps({"messages": r["messages"], "images": [name]}))
            body = ("\n".join(lines) + "\n").encode()
            add_bytes(tf, f"data/{split}/{split}.jsonl", body)
            manifest["files"][f"data/{split}/{split}.jsonl"] = {"records": len(lines),
                                                                 "sha256": hashlib.sha256(body).hexdigest()}
            for s, d in imgs:
                tf.add(s, arcname=d)
            manifest[f"{split}_images"] = len(imgs)
            print(f"{split}: {len(lines)} records, {len(imgs)} images", flush=True)

        train = sft_records(a.train)
        records("train", train)
        records("val", sft_records(os.path.join(a.val, "sft.jsonl")))
        sys_p, user_p = train[0]["messages"][0]["content"], train[0]["messages"][1]["content"]
        add_bytes(tf, "data/prompts.json", json.dumps({"system": sys_p, "user": user_p}, indent=1).encode())

        for split, d in [("val", a.val), ("test", a.test)]:
            with open(os.path.join(d, "items.csv")) as fh:
                rows = {r["img_index"]: r for r in csv.DictReader(fh)}  # one row per image
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["img_index", "image", "sample_id", "difficulty", "render_style", "n_rooms"])
            for r in rows.values():
                name = f"images/{os.path.basename(r['image_path'])}"
                w.writerow([r["img_index"], name, r["sample_id"], r["difficulty"], r["render_style"], r["n_rooms"]])
                if split == "test":
                    tf.add(r["image_path"], arcname=f"data/{split}/{name}")
            add_bytes(tf, f"data/{split}/items.csv", buf.getvalue().encode())
            manifest[f"{split}_items"] = len(rows)
            print(f"{split}: items.csv with {len(rows)} images", flush=True)
        add_bytes(tf, "data/MANIFEST.json", json.dumps(manifest, indent=1).encode())
    print("wrote", data, f"{os.path.getsize(data) / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
