"""Send benchmark images to a model on OpenRouter, one at a time, with a hard spending cap (Phase 4 baselines).

    python scripts/openrouter_run.py --ids 0,25,60,90,120 --cap 5 --out runs/test/out_gpt55_pilot.csv

Same system/user prompt and image (1,024 px long side) as the trained model; image sent at "high" detail.
Pinned to one provider (--provider, default openai) with no fallbacks, and OpenRouter's data collection set to deny.
Before each call it checks that the money spent so far plus the worst case for one more call (input + the output
cap at list price) stays under --cap; after each call it records the cost OpenRouter reports (usage.cost) in
<out>.costs.csv and prints the running total. Resumable: ids already in <out> are skipped (their cost still counts).
Output CSV matches the grader's format (id, raw_response, start_time, end_time, prompt_tokens, generation_tokens,
finish_reason), plus reasoning_tokens and cost.
Key: OPENROUTER_API_KEY in the environment, else read from --env-file (never printed).
"""
import argparse
import base64
import csv
import io
import json
import os
import sys
import time
import urllib.request

import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from floorgraph.prompts import SYSTEM_PROMPT, USER_PROMPT  # noqa: E402

PRICE = {"openai/gpt-5.5": (5e-6, 30e-6)}  # list price per token (input, output), for the worst-case check only
URL = "https://openrouter.ai/api/v1/chat/completions"


def key_from(env_file):
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k
    for line in open(os.path.expanduser(env_file)):
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.strip().split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("no OPENROUTER_API_KEY found")


def image_url(path, max_side=1024):
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        f = max_side / max(im.size)
        im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--ids", required=True, help="comma-separated img_index values")
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--provider", default="openai")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=24000)
    ap.add_argument("--cap", type=float, required=True, help="hard spending cap in USD for this output file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--env-file", default="~/spatial-reasoning/aerial/openrouter/.env")
    a = ap.parse_args()
    key = key_from(a.env_file)
    items = pd.read_csv(os.path.join(ROOT, "runs", a.split, "items.csv")).drop_duplicates("img_index").set_index("img_index")
    ids = [int(x) for x in a.ids.split(",")]
    costs_path = a.out + ".costs.csv"
    spent = float(pd.read_csv(costs_path).cost.sum()) if os.path.exists(costs_path) else 0.0
    done = set(pd.read_csv(a.out).id.astype(int)) if os.path.exists(a.out) else set()
    pin, pout = PRICE.get(a.model, (5e-6, 30e-6))
    worst = 2500 * pin + a.max_tokens * pout
    print(f"model {a.model} via {a.provider}, reasoning {a.effort}, output cap {a.max_tokens} tokens; "
          f"worst case per image ${worst:.2f}; spent so far ${spent:.4f} of ${a.cap:.2f}", flush=True)
    for i in ids:
        if i in done:
            print(f"image {i}: already done", flush=True)
            continue
        if spent + worst > a.cap:
            print(f"STOP before image {i}: ${spent:.4f} spent + ${worst:.2f} worst case would pass the ${a.cap:.2f} cap", flush=True)
            break
        body = {"model": a.model,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url(items.loc[i, "image_path"]), "detail": "high"}},
                                                          {"type": "text", "text": USER_PROMPT}]}],
                "reasoning": {"effort": a.effort}, "max_tokens": a.max_tokens, "temperature": 0,
                "provider": {"only": [a.provider], "allow_fallbacks": False, "data_collection": "deny"},
                "usage": {"include": True}}
        req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                resp = json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:400]
            print(f"image {i}: HTTP {e.code}: {msg}", flush=True)
            if e.code == 400 and "temperature" in msg:
                print("  (the model rejects temperature; re-run with it removed)", flush=True)
            break
        t1 = time.time()
        if "error" in resp:
            print(f"image {i}: error {json.dumps(resp['error'])[:400]}", flush=True)
            break
        ch = resp["choices"][0]
        u = resp.get("usage", {})
        cost = u.get("cost")
        if cost is None:
            cost = u.get("prompt_tokens", 0) * pin + u.get("completion_tokens", 0) * pout
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        finish = "length" if ch.get("finish_reason") == "length" else "stop"
        row = {"id": i, "raw_response": ch["message"].get("content") or "", "start_time": t0, "end_time": t1,
               "prompt_tokens": u.get("prompt_tokens"), "generation_tokens": u.get("completion_tokens"),
               "finish_reason": finish, "reasoning_tokens": rt, "cost": cost}
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        newc = not os.path.exists(costs_path)
        with open(costs_path, "a", newline="") as fh:
            w = csv.writer(fh)
            if newc:
                w.writerow(["id", "cost", "prompt_tokens", "completion_tokens", "reasoning_tokens", "seconds", "generation_id", "provider"])
            w.writerow([i, cost, u.get("prompt_tokens"), u.get("completion_tokens"), rt, round(t1 - t0, 1), resp.get("id"), resp.get("provider")])
        spent += float(cost)
        print(f"image {i}: {u.get('prompt_tokens')} in, {u.get('completion_tokens')} out ({rt} reasoning), {t1 - t0:.0f}s, "
              f"{finish}; cost ${float(cost):.4f}; spent ${spent:.4f} of ${a.cap:.2f}", flush=True)
    print(f"total spent: ${spent:.4f}", flush=True)


if __name__ == "__main__":
    main()
