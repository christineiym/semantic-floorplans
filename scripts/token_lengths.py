"""Measure training sequence lengths with the fine-tuning model's own tokenizer and image processor.

    python scripts/token_lengths.py --sft runs/train/sft.jsonl --model checkpoints/qwen3.5-4b-tok --n 3000

For each sampled record: target tokens (minified JSON answer), prompt tokens (system + user
through the chat template), and image tokens (from the image processor's resize grid).
Prints percentiles and the max length that covers p99 of the total.
"""
import argparse
import json
import random

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--model", required=True, help="folder or hub id with the tokenizer and preprocessor config")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoImageProcessor, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    improc = AutoImageProcessor.from_pretrained(a.model)
    merge = getattr(improc, "merge_size", 2)

    with open(a.sft) as fh:
        lines = fh.readlines()
    random.Random(a.seed).shuffle(lines)
    recs = [json.loads(l) for l in lines[: a.n]]

    system, user = recs[0]["messages"][0]["content"], recs[0]["messages"][1]["content"].replace("<image>", "")
    prompt_msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    ids = tok.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
    if isinstance(ids, dict) or hasattr(ids, "keys"):  # transformers >= 5 returns a BatchEncoding
        ids = ids["input_ids"]
    prompt_tokens = len(ids)

    tgt, img, n_rooms = [], [], []
    for r in recs:
        answer = r["messages"][2]["content"]
        tgt.append(len(tok(answer, add_special_tokens=False)["input_ids"]) + 1)  # + end-of-turn
        n_rooms.append(len(json.loads(answer)["rooms"]))
        with Image.open(r["images"][0]) as im:
            out = improc(images=im.convert("RGB"), return_tensors="np")
        t, h, w = out["image_grid_thw"][0]
        img.append(int(t * h * w) // (merge * merge) + 2)  # + vision start/end tokens

    tgt, img = np.array(tgt), np.array(img)
    total = tgt + img + prompt_tokens
    q = [50, 90, 95, 99, 100]
    print(f"records measured: {len(recs)} of {len(lines)}")
    print(f"prompt tokens (system + user, chat template): {prompt_tokens}")
    for name, v in [("target", tgt), ("image", img), ("total", total)]:
        print(f"{name:7s} " + "  ".join(f"p{k}={int(np.percentile(v, k))}" for k in q))
    print(f"target tokens per room: median {np.median(tgt / np.array(n_rooms)):.0f}")
    p99 = int(np.percentile(total, 99))
    print(f"max length covering p99 of totals: {p99} -> suggest cutoff_len {int(np.ceil(p99 / 512) * 512)}")
    print(f"share of records over 8192 tokens: {(total > 8192).mean():.2%}; over 16384: {(total > 16384).mean():.2%}")


if __name__ == "__main__":
    main()
