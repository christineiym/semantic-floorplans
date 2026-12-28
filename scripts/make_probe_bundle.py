"""Build the self-contained GPU probe bundle: code from transfer/gpu/ plus a handful of training records
chosen by exact token length, a few validation images for a generation test, and the token count of a
full epoch (so the probe can project training time).

    python scripts/make_probe_bundle.py --sft runs/train/sft.jsonl --val-items runs/val/items.csv \
        --model checkpoints/qwen3.5-4b --out dist/floorplan_gpu_probe

Writes OUT/ and OUT.tar.gz. Lengths are computed exactly as the trainer builds sequences:
chat-template prompt (thinking off) + image tokens + answer + <|im_end|>.
"""
import argparse
import json
import os
import shutil
import sys
import tarfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "transfer", "gpu"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--val-items", required=True)
    ap.add_argument("--model", required=True, help="folder with the processor config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-median", type=int, default=10)
    a = ap.parse_args()

    import pandas as pd
    from transformers import AutoProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    import train_lora as T

    proc = AutoProcessor.from_pretrained(a.model)
    ip, tok = proc.image_processor, proc.tokenizer
    recs = T.read_jsonl(a.sft)
    print(f"{len(recs)} records", flush=True)

    # prompt tokens without the image pad tokens (constant across records)
    text = proc.apply_chat_template(T.chat_messages(recs[0], with_answer=False), tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
    prompt_tok = len(tok(text, add_special_tokens=False)["input_ids"]) - 1  # minus the single <|image_pad|>
    factor = ip.patch_size * ip.merge_size
    lo, hi = ip.size["shortest_edge"], ip.size["longest_edge"]

    def img_tokens(path):
        with Image.open(path) as im:
            w, h = im.size
        rh, rw = smart_resize(h, w, factor=factor, min_pixels=lo, max_pixels=hi)
        return (rh // factor) * (rw // factor)

    answers = [r["messages"][2]["content"] for r in recs]
    ans_tok = np.array([len(x) for x in tok(answers, add_special_tokens=False)["input_ids"]]) + 1  # + <|im_end|>
    im_tok = np.array([img_tokens(r["images"][0]) for r in recs])
    total = prompt_tok + im_tok + ans_tok
    print("total tokens p50/p95/max:", int(np.median(total)), int(np.percentile(total, 95)), int(total.max()))

    # check the formula against the real processor on a few records
    for i in [int(np.argmax(total)), int(np.argmin(total))]:
        real = T.encode(recs[i], proc, device="cpu")["input_ids"].shape[1]
        assert abs(real - total[i]) <= 2, (real, total[i])

    order = np.argsort(total)
    med = order[len(order) // 2 - a.n_median // 2: len(order) // 2 + (a.n_median + 1) // 2]
    ladder = []
    for target in [3500, 4200, 4800, 5400, int(total.max())]:
        j = int(order[np.searchsorted(total[order], target, side="left").clip(0, len(order) - 1)])
        if j not in ladder:
            ladder.append(j)

    out = a.out
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "probe_data", "images"))
    for f in os.listdir(os.path.join(HERE, "..", "transfer", "gpu")):
        src = os.path.join(HERE, "..", "transfer", "gpu", f)
        if os.path.isfile(src) and not f.endswith(".pyc"):
            shutil.copy(src, out)

    for f in ["LICENSE", "NOTICE"]:
        shutil.copy(os.path.join(HERE, "..", f), out)

    with open(os.path.join(out, "probe_data", "probe.jsonl"), "w") as fh:
        for kind, idx in [("median", med), ("long", ladder)]:
            for i in idx:
                r = recs[int(i)]
                name = f"train_{int(i):06d}.png"
                shutil.copy(r["images"][0], os.path.join(out, "probe_data", "images", name))
                fh.write(json.dumps({"kind": kind, "total_tokens": int(total[i]), "messages": r["messages"],
                                     "images": [f"images/{name}"]}) + "\n")

    items = pd.read_csv(a.val_items).drop_duplicates("img_index")
    gen = []
    for _, r in items.head(2).iterrows():
        name = f"val_{int(r['img_index']):05d}.png"
        shutil.copy(r["image_path"], os.path.join(out, "probe_data", "images", name))
        gen.append({"image": f"images/{name}", "n_rooms": int(r["n_rooms"])})
    stats = {"n_records": len(recs), "epoch_tokens": int(total.sum()), "epoch_answer_tokens": int(ans_tok.sum()),
             "p50_total": int(np.median(total)), "p95_total": int(np.percentile(total, 95)),
             "max_total": int(total.max()), "prompt_tokens": prompt_tok,
             "length_quantiles": [int(x) for x in np.percentile(total, np.linspace(0, 100, 1001))], "generation_items": gen,
             "system_prompt": recs[0]["messages"][0]["content"], "user_prompt": recs[0]["messages"][1]["content"]}
    with open(os.path.join(out, "probe_data", "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if not k.endswith("prompt") and k != "length_quantiles"}, indent=1))
    print("ladder lengths:", [int(total[i]) for i in ladder], "median lengths:", [int(total[i]) for i in med])

    with tarfile.open(out + ".tar.gz", "w:gz") as tf:
        tf.add(out, arcname=os.path.basename(out))
    print("wrote", out + ".tar.gz", f"{os.path.getsize(out + '.tar.gz') / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
