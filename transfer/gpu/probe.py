"""GPU probe: can this card fine-tune Qwen3.5-4B (4-bit) and Qwen3.5-2B (bf16), and how fast?

    python probe.py                      # both configurations, about 20 minutes once models are downloaded
    python probe.py --configs 2b-q4      # another configuration (see CONFIGS)

For each configuration it loads the model with LoRA exactly as train_lora.py does, then runs real
training steps (forward, backward, optimizer):
  1. ten records of median length  -> training speed (tokens/s) and a projected time per epoch
  2. the longest records, shortest first (about 3.5k ... 6k tokens) -> peak memory; stops at the first
     out-of-memory and reports the longest length that fit
  3. a short generation (256 tokens, greedy) on two validation images -> generation speed

Results: probe_results.json and probe_summary.txt in this folder. Send probe_summary.txt back.
Nothing is uploaded anywhere.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
import logging
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

import train_lora as T

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {
    "4b-q4": {"model": "models/qwen3.5-4b", "quant4": True},
    "2b-bf16": {"model": "models/qwen3.5-2b", "quant4": False},
    "2b-q4": {"model": "models/qwen3.5-2b", "quant4": True},
    "4b-bf16": {"model": "models/qwen3.5-4b", "quant4": False},
}
GB = 2**30
DEV = os.environ.get("FLOORPLAN_DEVICE", "cuda")  # "mps" only for a dry run of this script on a Mac


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()
    elif DEV == "mps":
        torch.mps.synchronize()


def mem_now():
    return torch.cuda.memory_allocated() if DEV == "cuda" else torch.mps.current_allocated_memory()


def mem_peak():
    return torch.cuda.max_memory_allocated() if DEV == "cuda" else torch.mps.driver_allocated_memory()


def reset_peak():
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()


def free_cache():
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    elif DEV == "mps":
        torch.mps.empty_cache()


def env_info() -> dict:
    import importlib.metadata as md
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda}
    if DEV == "cuda":
        info.update(gpu=torch.cuda.get_device_name(0), bf16=torch.cuda.is_bf16_supported(),
                    gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / GB, 2))
    else:
        info.update(gpu=f"{DEV} (dry run)", bf16=True, gpu_total_gb=0)
    for p in ["transformers", "peft", "bitsandbytes", "accelerate", "flash-linear-attention", "fla-core", "triton"]:
        try:
            info[p] = md.version(p)
        except md.PackageNotFoundError:
            info[p] = None
    return info


class FallbackLog(logging.Handler):
    """Collects transformers' "falling back to its reference PyTorch implementation" warnings, which say
    that a fast kernel (flash-linear-attention, causal-conv1d) is not being used."""
    def __init__(self):
        super().__init__()
        self.ops = set()

    def emit(self, record):
        msg = record.getMessage()
        if "falling back" in msg:
            self.ops.add(msg.split("`")[1] if "`" in msg else msg[:60])


FALLBACKS = FallbackLog()


def step(model, opt, batch, chunk):
    sync()
    t = time.time()
    loss, _ = T.forward_loss(model, batch, chunk)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    sync()
    return time.time() - t, loss.item()


def probe_config(name, cfg, recs, stats, a) -> dict:
    res = {"config": name, "lora_r": a.lora_r, "ok": False}
    path = os.path.join(HERE, cfg["model"])
    if not os.path.isdir(path):
        res["error"] = f"model folder not found: {path} (run download_models.sh)"
        return res
    free_cache()
    reset_peak()
    t = time.time()
    model, proc = T.load_model(path, cfg["quant4"], a.lora_r, 2 * a.lora_r, device=DEV)
    res["load_s"] = round(time.time() - t, 1)
    res["mem_after_load_gb"] = round(mem_now() / GB, 2)
    tr, tot = T.count_params(model)
    res["trainable_m"] = round(tr / 1e6, 1)
    print(f"[{name}] loaded in {res['load_s']}s, {res['mem_after_load_gb']} GB, {res['trainable_m']}M trainable",
          flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    model.train()

    med = [r for r in recs if r["kind"] == "median"]
    times, toks = [], []
    for i, r in enumerate(med):
        b = T.encode(r, proc, DEV)
        n = b["input_ids"].shape[1]
        dt, loss = step(model, opt, b, a.loss_chunk)
        print(f"[{name}] median step {i + 1}/{len(med)}: {n} tokens, {dt:.1f}s, loss {loss:.3f}, "
              f"peak {mem_peak() / GB:.2f} GB", flush=True)
        if i >= 2:  # first steps include warm-up / kernel compilation
            times.append(dt)
            toks.append(n)
    tps = sum(toks) / sum(times)
    res["median_tokens"] = int(sum(toks) / len(toks))
    res["median_step_s"] = round(sum(times) / len(times), 2)
    res["train_tok_per_s"] = round(tps, 1)
    res["epoch_hours"] = round(stats["epoch_tokens"] / tps / 3600, 1)
    res["peak_median_gb"] = round(mem_peak() / GB, 2)
    res["slow_fallback_ops"] = sorted(FALLBACKS.ops)

    longs = sorted([r for r in recs if r["kind"] == "long"], key=lambda r: r["total_tokens"])
    res["long"] = []
    res["max_fit_tokens"] = res["median_tokens"]
    for r in longs:
        reset_peak()
        b = None
        try:
            b = T.encode(r, proc, DEV)
            n = b["input_ids"].shape[1]
            dt, loss = step(model, opt, b, a.loss_chunk)
            pk = mem_peak() / GB
            res["long"].append({"tokens": n, "step_s": round(dt, 1), "peak_gb": round(pk, 2), "ok": True})
            res["max_fit_tokens"] = n
            print(f"[{name}] long step: {n} tokens, {dt:.1f}s, peak {pk:.2f} GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            res["long"].append({"tokens": r["total_tokens"], "ok": False, "error": "out of memory"})
            print(f"[{name}] long step: {r['total_tokens']} tokens -> OUT OF MEMORY", flush=True)
            del b
            opt.zero_grad(set_to_none=True)
            free_cache()
            break
    res["records_over_fit_share"] = None
    if "length_quantiles" in stats:
        q = stats["length_quantiles"]  # 0.1-percentile steps of record length
        res["records_over_fit_share"] = round(sum(1 for v in q[1:] if v > res["max_fit_tokens"]) / (len(q) - 1), 4)

    # generation speed (adapter is untrained, so this is the base model's behaviour)
    model.eval()
    gen = []
    from PIL import Image
    for g in stats["generation_items"]:
        rec = {"messages": [{"content": stats["system_prompt"]}, {"content": stats["user_prompt"]}, {"content": ""}],
               "images": [os.path.join(HERE, "probe_data", g["image"])]}
        text = proc.apply_chat_template(T.chat_messages(rec, with_answer=False), tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
        with Image.open(rec["images"][0]) as im:
            enc = proc(text=[text], images=[im.convert("RGB")], return_tensors="pt").to(DEV)
        sync()
        t = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.gen_tokens, do_sample=False, use_cache=True)
        sync()
        dt = time.time() - t
        new = out[0, enc["input_ids"].shape[1]:]
        txt = proc.tokenizer.decode(new, skip_special_tokens=True)
        gen.append({"new_tokens": int(len(new)), "s": round(dt, 1), "tok_per_s": round(len(new) / dt, 1),
                    "looks_like_json": '"rooms"' in txt[:200], "head": txt[:80]})
        print(f"[{name}] generate: {len(new)} tokens in {dt:.1f}s", flush=True)
    res["generation"] = gen
    res["gen_tok_per_s"] = round(sum(g["new_tokens"] for g in gen) / sum(g["s"] for g in gen), 1)
    res["ok"] = True
    del model, opt
    free_cache()
    return res


def summarize(env, results, stats) -> str:
    L = ["FLOORPLAN GPU PROBE", "=" * 60,
         f"GPU {env['gpu']} ({env['gpu_total_gb']} GB), torch {env['torch']} (CUDA {env['cuda_runtime']}), "
         f"python {env['python']}",
         f"transformers {env['transformers']}, peft {env['peft']}, bitsandbytes {env['bitsandbytes']}, "
         f"fla {env['flash-linear-attention']}, triton {env['triton']}",
         f"full epoch: {stats['n_records']} records, {stats['epoch_tokens'] / 1e6:.1f}M tokens; "
         f"longest record {stats['max_total']} tokens", ""]
    for r in results:
        L.append(f"[{r['config']}]  LoRA r{r['lora_r']}")
        if not r.get("ok"):
            L.append(f"  FAILED: {r.get('error', '?')}")
            if r.get("traceback"):
                L.append("  " + r["traceback"].strip().splitlines()[-1])
            L.append("")
            continue
        L += [f"  loaded {r['mem_after_load_gb']} GB, {r['trainable_m']}M trainable; slow fallback ops: "
              f"{r['slow_fallback_ops'] or 'none'}",
              f"  median record ({r['median_tokens']} tok): {r['median_step_s']} s/step, "
              f"{r['train_tok_per_s']} tok/s, peak {r['peak_median_gb']} GB",
              f"  projected 1 epoch: {r['epoch_hours']} h ({r['epoch_hours'] / 24:.1f} days)",
              "  long records: " + ", ".join(
                  f"{x['tokens']} tok {'%.2f GB' % x['peak_gb'] if x['ok'] else 'OOM'}" for x in r["long"]),
              f"  longest that fit: {r['max_fit_tokens']} tokens (dataset max {stats['max_total']}; "
              f"records longer: {100 * (r['records_over_fit_share'] or 0):.1f}%)",
              f"  generation: {r['gen_tok_per_s']} tok/s; answer looks like our JSON: "
              f"{[g['looks_like_json'] for g in r['generation']]}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="4b-q4,2b-bf16", help=f"comma list from {list(CONFIGS)}")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--loss-chunk", type=int, default=512)
    ap.add_argument("--gen-tokens", type=int, default=256)
    a = ap.parse_args()
    if DEV == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to PyTorch; run check_env.py")
    recs = T.read_jsonl(os.path.join(HERE, "probe_data", "probe.jsonl"))
    with open(os.path.join(HERE, "probe_data", "stats.json")) as fh:
        stats = json.load(fh)
    logging.getLogger("transformers").addHandler(FALLBACKS)
    env = env_info()
    print(json.dumps(env), flush=True)
    results = []
    for name in a.configs.split(","):
        name = name.strip()
        try:
            results.append(probe_config(name, CONFIGS[name], recs, stats, a))
        except Exception as e:
            results.append({"config": name, "lora_r": a.lora_r, "ok": False, "error": repr(e)[:500],
                            "traceback": traceback.format_exc()})
            print(traceback.format_exc(), flush=True)
            free_cache()
        with open(os.path.join(HERE, "probe_results.json"), "w") as fh:
            json.dump({"env": env, "results": results}, fh, indent=1)
    s = summarize(env, results, stats)
    with open(os.path.join(HERE, "probe_summary.txt"), "w") as fh:
        fh.write(s + "\n")
    print("\n" + s)
    print(f"\nwrote {os.path.join(HERE, 'probe_summary.txt')} and probe_results.json")


if __name__ == "__main__":
    main()
