"""Write the fine-tuned model's answers for benchmark images, in the grader's CSV format.

    python predict.py --adapter runs/lora_4b/best_val_loss --items data/val/items.csv --out preds/val_best.csv
    python predict.py --base-only --items data/val/items.csv --out preds/val_base.csv     # untuned 4B, for comparison

Normally started through ./predict.sh. Output columns: id, raw_response, start_time, end_time,
prompt_tokens, generation_tokens, finish_reason ("length" = hit --max-new-tokens, i.e. cut off).
Resumable: images already in the output CSV are skipped, so re-running continues where it stopped.
Progress goes to <out>.status.json (shown by ./status.sh).

Same prompt and chat format as training (thinking off, empty think block); greedy decoding.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image

import train_lora as T

HERE = os.path.dirname(os.path.abspath(__file__))


def load_for_inference(model_path: str, adapter: str | None, quant4: bool = True):
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    kw = {"dtype": torch.bfloat16}
    if quant4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
        kw["device_map"] = {"": 0}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **kw)
    if not quant4:
        model.to(T.DEV)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, AutoProcessor.from_pretrained(model_path)


def write_status(path, obj):
    obj["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    T.write_json_atomic(path, obj)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/qwen3.5-4b")
    ap.add_argument("--adapter", default=None, help="LoRA folder, e.g. runs/lora_4b/best_val_loss")
    ap.add_argument("--base-only", action="store_true", help="no adapter: the untuned model")
    ap.add_argument("--items", required=True, help="CSV with img_index and image columns")
    ap.add_argument("--prompts", default="data/prompts.json", help="system and user prompt used in training")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=6500)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-quant4", dest="quant4", action="store_false", help="bf16 model instead of 4-bit")
    a = ap.parse_args()
    if not a.adapter and not a.base_only:
        raise SystemExit("give --adapter FOLDER, or --base-only for the untuned model")
    if a.adapter and not os.path.isdir(a.adapter):
        raise SystemExit(f"adapter folder not found: {a.adapter}")

    with open(a.items) as fh:
        items = list(csv.DictReader(fh))
    if a.limit:
        items = items[: a.limit]
    base = os.path.dirname(os.path.abspath(a.items))
    with open(a.prompts) as fh:
        prompts = json.load(fh)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            done = {int(r["id"]) for r in csv.DictReader(fh)}
    todo = [r for r in items if int(r["img_index"]) not in done]
    status_path = a.out + ".status.json"
    status = {"state": "loading", "out": a.out, "adapter": a.adapter, "total": len(items), "done": len(done),
              "cut_off": 0, "pid": os.getpid()}
    write_status(status_path, status)
    print(f"{len(items)} images, {len(done)} already done, {len(todo)} to go", flush=True)
    if not todo:
        status["state"] = "finished"
        write_status(status_path, status)
        return

    try:
        model, proc = load_for_inference(a.model, a.adapter, a.quant4)
        eos = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        rec = {"messages": [{"content": prompts["system"]}, {"content": prompts["user"]}, {"content": ""}]}
        text = proc.apply_chat_template(T.chat_messages(rec, with_answer=False), tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
        new_file = not os.path.exists(a.out)
        fh = open(a.out, "a", newline="")
        w = csv.writer(fh)
        if new_file:
            w.writerow(["id", "raw_response", "start_time", "end_time", "prompt_tokens", "generation_tokens",
                        "finish_reason"])
        status["state"] = "running"
        t_run = time.time()
        for k, r in enumerate(todo):
            path = r["image"] if os.path.isabs(r["image"]) else os.path.join(base, r["image"])
            with Image.open(path) as im:
                enc = proc(text=[text], images=[im.convert("RGB")], return_tensors="pt").to(T.DEV)
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, use_cache=True,
                                     eos_token_id=eos, pad_token_id=proc.tokenizer.pad_token_id or eos)
            t1 = time.time()
            new = out[0, enc["input_ids"].shape[1]:]
            hit_eos = len(new) > 0 and int(new[-1]) == eos
            finish = "stop" if hit_eos or len(new) < a.max_new_tokens else "length"
            answer = proc.tokenizer.decode(new, skip_special_tokens=True)
            w.writerow([int(r["img_index"]), answer, t0, t1, enc["input_ids"].shape[1], len(new), finish])
            fh.flush()
            status["done"] += 1
            status["cut_off"] += finish == "length"
            per = (time.time() - t_run) / (k + 1)
            status.update(sec_per_image=round(per, 1), eta_h=round(per * (len(todo) - k - 1) / 3600, 2))
            write_status(status_path, status)
            print(f"[{status['done']}/{len(items)}] image {r['img_index']}: {len(new)} tokens in {t1 - t0:.0f}s"
                  f" ({finish}); about {status['eta_h']:.1f} h left", flush=True)
        fh.close()
        status["state"] = "finished"
        write_status(status_path, status)
        print(f"DONE: wrote {a.out}", flush=True)
    except BaseException as e:
        status.update(state="failed", error=repr(e)[:500])
        write_status(status_path, status)
        raise


if __name__ == "__main__":
    main()
