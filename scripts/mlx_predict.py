"""Run a Qwen3.5 model (optionally with a LoRA adapter) on benchmark items with MLX, on Apple silicon,
and write answers in sightline's output format so `run_benchmark.py grade` can score them.

    .venv-mlx/bin/python scripts/mlx_predict.py --model checkpoints/qwen3.5-4b \
        --items runs/val/items.csv --out runs/val/out_mlx_base.csv --limit 6
    .venv-mlx/bin/python scripts/mlx_predict.py --model checkpoints/qwen3.5-4b --adapter runs/smoke_mlx/adapters \
        --items runs/val/items.csv --out runs/val/out_mlx_smoke.csv --limit 6

Thinking is turned off (the training records use an empty <think></think> block), decoding is greedy.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N images of items.csv")
    ap.add_argument("--ids", default=None, help="comma-separated img_index values to run (instead of --limit)")
    ap.add_argument("--max-tokens", type=int, default=6500)
    a = ap.parse_args()

    import pandas as pd
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from floorgraph.prompts import SYSTEM_PROMPT, USER_PROMPT

    items = pd.read_csv(a.items).drop_duplicates("img_index")
    if a.ids:
        items = items[items.img_index.isin([int(x) for x in a.ids.split(",")])]
    if a.limit:
        items = items.head(a.limit)
    model, processor = load(a.model, adapter_path=a.adapter)
    config = model.config if isinstance(model.config, dict) else model.config.__dict__
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": USER_PROMPT}]
    prompt = apply_chat_template(processor, config, messages, num_images=1, enable_thinking=False)

    done = set()
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:  # resume: keep answers already written
        done = set(pd.read_csv(a.out)["id"].astype(int))
    with open(a.out, "a" if done else "w", newline="") as fh:
        w = csv.writer(fh)
        if not done:
            w.writerow(["id", "raw_response", "start_time", "end_time", "prompt_tokens", "generation_tokens", "gen_tps", "finish_reason"])
        todo = items[~items.img_index.astype(int).isin(done)]
        print(f"{len(done)} already done, {len(todo)} to go", flush=True)
        for _, r in todo.iterrows():
            t0 = time.time()
            res = generate(model, processor, prompt, image=[r["image_path"]], max_tokens=a.max_tokens, temperature=0.0)
            t1 = time.time()
            w.writerow([int(r["img_index"]), res.text, t0, t1, getattr(res, "prompt_tokens", ""),
                        getattr(res, "generation_tokens", ""), round(getattr(res, "generation_tps", 0.0), 1),
                        "length" if getattr(res, "generation_tokens", 0) >= a.max_tokens else "stop"])
            fh.flush()
            print(f"img {int(r['img_index'])}: {getattr(res, 'generation_tokens', '?')} tokens in {t1 - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
