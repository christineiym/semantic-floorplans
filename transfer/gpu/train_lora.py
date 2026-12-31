"""LoRA fine-tuning of Qwen3.5 (4B or 2B) on floor-plan -> JSON records, on one NVIDIA GPU.

Written for small cards (RTX 3080, 10 GB):
  * --quant4 loads the model in 4-bit NF4 (QLoRA); embeddings and lm_head stay bf16. Note: the vision tower is
    quantized too: llm_int8_skip_modules=["visual"] does not match "model.visual.*" in transformers 5.27
    (names match from the start or as a suffix). All released runs were trained and evaluated this way.
  * gradient checkpointing on the language model
  * the loss is computed in chunks over answer tokens only, so the full (sequence x 248k vocab)
    logits tensor is never built; this is what lets ~6k-token examples fit
  * the vision tower is frozen; LoRA goes on every language-model attention / linear-attention / MLP projection

Records are sightline SFT JSONL lines: {"messages": [system, user, assistant], "images": [path]}.
Relative image paths are resolved against the JSONL file's folder.

The chat format is the model's own template with enable_thinking=False, i.e. the assistant turn starts
with an empty <think></think> block -- exactly what inference renders, so training and serving match.
Only the answer and its <|im_end|> are trained on.

This file is imported by probe.py; it is also the full trainer (normally started by train.sh):
    python train_lora.py --model models/qwen3.5-4b --quant4 --train data/train/train.jsonl \
        --val data/val/val.jsonl --out runs/lora_4b

For a long unattended run it:
  * resumes automatically from OUT/latest (adapter + optimizer + position) when restarted
  * writes OUT/status.json (state, progress, loss, ETA, last checkpoint) after every few steps
  * writes OUT/DONE at the end, or OUT/FAILED (with the traceback) if it crashes
  * stops on a NaN/inf loss or gradient instead of training on garbage
  * skips an example that runs out of GPU memory (logged), and stops if too many do
  * saves checkpoints by writing a temporary copy first, so a crash mid-save can't corrupt them
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from PIL import Image

LORA_TARGET = (r".*model\.language_model\.layers\.\d+\."
               r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)")
ANSWER_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


# ---------------- model ----------------
def load_model(path: str, quant4: bool, lora_r: int = 64, lora_alpha: int = 128, lora_dropout: float = 0.05,
               grad_ckpt: bool = True, device: str = "cuda", adapter: str | None = None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    kw = {"dtype": torch.bfloat16}
    if quant4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
        kw["device_map"] = {"": 0}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(path, **kw)
    if not quant4:
        model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    if grad_ckpt:
        # (transformers 5.27 calls this deprecated; its replacement takes different arguments, so keep it)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none",
                         target_modules=LORA_TARGET)
        model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():  # LoRA weights in fp32 for a stable optimizer
        if p.requires_grad:
            p.data = p.data.float()
    processor = AutoProcessor.from_pretrained(path)
    return model, processor


def count_params(model) -> tuple[int, int]:
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return train, total


# ---------------- data ----------------
def read_jsonl(path: str) -> list[dict]:
    base = os.path.dirname(os.path.abspath(path))
    recs = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                r["images"] = [p if os.path.isabs(p) else os.path.join(base, p) for p in r["images"]]
                recs.append(r)
    return recs


def chat_messages(rec: dict, with_answer: bool = True) -> list[dict]:
    system, user, answer = rec["messages"][0]["content"], rec["messages"][1]["content"], rec["messages"][2]["content"]
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user.replace("<image>", "")}]}]
    if with_answer:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def encode(rec: dict, processor, device="cuda") -> dict:
    """Tokenize one record; labels are -100 except the answer and its <|im_end|>."""
    text = processor.apply_chat_template(chat_messages(rec), tokenize=False, enable_thinking=False)
    if ANSWER_PREFIX not in text:
        raise ValueError("chat template did not render the expected empty think block")
    with Image.open(rec["images"][0]) as im:
        img = im.convert("RGB")
    enc = processor(text=[text], images=[img], return_tensors="pt")
    ids = enc["input_ids"][0]
    prefix = processor.tokenizer(ANSWER_PREFIX, add_special_tokens=False)["input_ids"]
    start = _find_last(ids.tolist(), prefix)
    if start < 0:
        raise ValueError("answer prefix not found in token ids")
    labels = torch.full_like(ids, -100)
    a = start + len(prefix)
    end = len(ids)
    if processor.tokenizer.decode(ids[-1:]).strip() == "":  # trailing newline after <|im_end|>
        end -= 1
    labels[a:end] = ids[a:end]
    enc["labels"] = labels[None]
    return {k: v.to(device) for k, v in enc.items()}


def _find_last(seq: list[int], sub: list[int]) -> int:
    n = len(sub)
    for i in range(len(seq) - n, -1, -1):
        if seq[i:i + n] == sub:
            return i
    return -1


# ---------------- loss ----------------
def _chunk_ce(lm_head, h, y):
    return F.cross_entropy(lm_head(h).float(), y, reduction="sum")


def forward_loss(model, batch: dict, chunk: int = 512) -> tuple[torch.Tensor, int]:
    """Mean cross-entropy over answer tokens, with the lm_head + softmax done in checkpointed chunks."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    h = inner.model(**inputs, use_cache=False).last_hidden_state[0]  # (T, H)
    labels = batch["labels"][0]
    keep = labels[1:] != -100
    hs, ys = h[:-1][keep], labels[1:][keep]
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, len(ys), chunk):
        total = total + torch.utils.checkpoint.checkpoint(_chunk_ce, inner.lm_head, hs[i:i + chunk], ys[i:i + chunk],
                                                          use_reentrant=False)
    n = int(len(ys))
    return total / max(n, 1), n


# ---------------- training ----------------
def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


DEV = os.environ.get("FLOORPLAN_DEVICE", "cuda")  # "mps" only for dry runs on a Mac


def peak_gb() -> float:
    if DEV == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return torch.mps.driver_allocated_memory() / 2**30 if DEV == "mps" else 0.0


def free_cache():
    import gc
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


@torch.no_grad()
def eval_loss(model, processor, recs, chunk=512) -> float:
    model.eval()
    tot, n = 0.0, 0
    for r in recs:
        loss, k = forward_loss(model, encode(r, processor, DEV), chunk)
        tot += loss.item() * k
        n += k
    model.train()
    return tot / max(n, 1)


# ---------------- run bookkeeping ----------------
def write_json_atomic(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def save_adapter_atomic(model, path: str) -> None:
    """Write to path.tmp, then swap in, so a crash mid-save never leaves a half-written adapter."""
    import shutil
    tmp, old = path + ".tmp", path + ".old"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    if os.path.exists(path):
        os.replace(path, old)
    os.replace(tmp, path)
    shutil.rmtree(old, ignore_errors=True)


class Prefetcher:
    """Prepares (image + tokens) for the next examples on a CPU thread while the GPU trains."""
    def __init__(self, recs, order, start, end, processor, depth=4):
        import queue
        import threading
        self.q = queue.Queue(maxsize=depth)
        def work():
            for i in range(start, end):
                rec = recs[order[i]]
                try:
                    self.q.put((i, rec, encode(rec, processor, "cpu"), None))
                except Exception as e:  # a broken record is reported by the trainer, not fatal here
                    self.q.put((i, rec, None, e))
            self.q.put(None)
        threading.Thread(target=work, daemon=True).start()

    def __iter__(self):
        while (x := self.q.get()) is not None:
            yield x


def train(a):
    import traceback
    os.makedirs(a.out, exist_ok=True)
    status_path = os.path.join(a.out, "status.json")
    for marker in ("DONE", "FAILED", "STOP"):
        if os.path.exists(os.path.join(a.out, marker)):
            os.remove(os.path.join(a.out, marker))
    status = {"state": "starting", "pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "out": os.path.abspath(a.out)}
    write_json_atomic(status_path, status)
    try:
        _train(a, status, status_path)
    except BaseException as e:
        status.update(state="failed", error=repr(e)[:1000], traceback=traceback.format_exc()[-4000:],
                      failed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_json_atomic(status_path, status)
        with open(os.path.join(a.out, "FAILED"), "w") as fh:
            fh.write(traceback.format_exc())
        raise


def _train(a, status, status_path):
    torch.manual_seed(a.seed)
    state_path = os.path.join(a.out, "trainer_state.json")
    resume = a.resume and os.path.exists(state_path) and os.path.isdir(os.path.join(a.out, "latest"))
    model, processor = load_model(a.model, a.quant4, a.lora_r, a.lora_alpha, device=DEV,
                                  adapter=os.path.join(a.out, "latest") if resume else None)
    tr, tot = count_params(model)
    print(f"trainable {tr / 1e6:.1f}M of {tot / 1e9:.2f}B params", flush=True)
    recs = read_jsonl(a.train)
    if a.limit:
        recs = recs[: a.limit]
    val = read_jsonl(a.val)[: a.val_limit] if a.val else []
    order = list(range(len(recs)))
    random.Random(a.seed).shuffle(order)
    n_items = int(len(order) * a.epochs)
    order = (order * math.ceil(a.epochs))[:n_items]
    total_steps = math.ceil(n_items / a.grad_accum)
    warmup = max(1, int(a.warmup_ratio * total_steps))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))

    step, item, best, skipped, history = 0, 0, float("inf"), [], []
    if resume:
        st = json.load(open(state_path))
        opt.load_state_dict(torch.load(os.path.join(a.out, "latest", "optimizer.pt"), weights_only=False))
        step, item, best, skipped = st["step"], st["item"], st.get("best_val_loss", float("inf")), st.get("skipped", [])
        print(f"RESUMED from step {step} of {total_steps} (example {item} of {n_items})", flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    log.write(json.dumps({"event": "resume" if resume else "start", "step": step, "time": time.time()}) + "\n")
    status.update(state="running", total_steps=total_steps, n_examples=n_items, resumed_from_step=step if resume else None,
                  settings={k: v for k, v in vars(a).items()})
    write_json_atomic(status_path, status)

    def checkpoint(tag_val=None):
        nonlocal best
        save_adapter_atomic(model, os.path.join(a.out, "latest"))
        torch.save(opt.state_dict(), os.path.join(a.out, "latest", "optimizer.pt"))
        if a.keep_every and step % a.keep_every == 0:
            save_adapter_atomic(model, os.path.join(a.out, f"step_{step:06d}"))
        st = {"step": step, "item": item, "best_val_loss": best, "skipped": skipped, "time": time.time()}
        write_json_atomic(state_path, st)
        status.update(last_checkpoint_step=step, last_checkpoint_time=time.strftime("%Y-%m-%d %H:%M:%S"))

    model.train()
    t_start, t0, run_loss, run_tok, n_log = time.time(), time.time(), 0.0, 0, 0
    items_at_start = item
    it = iter(Prefetcher(recs, order, item, n_items, processor))
    while item < n_items:
        acc_loss, acc_tok, acc_n = 0.0, 0, 0
        for _ in range(a.grad_accum):
            if item >= n_items:
                break
            i, rec, batch, err = next(it)
            item = i + 1
            if err is not None:
                skipped.append({"example": i, "image": rec["images"][0], "reason": repr(err)[:200]})
                print(f"SKIPPED example {i}: could not read it ({err!r})", flush=True)
                continue
            try:
                batch = {k: v.to(DEV) for k, v in batch.items()}
                loss, k = forward_loss(model, batch, a.loss_chunk)
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"loss is {loss.item()} at example {i} (step {step})")
                (loss / a.grad_accum).backward()
            except Exception as e:
                if not is_oom(e):
                    raise
                del batch
                free_cache()
                skipped.append({"example": i, "image": rec["images"][0], "reason": "out of GPU memory"})
                print(f"SKIPPED example {i}: out of GPU memory ({len(skipped)} skipped so far)", flush=True)
                if len(skipped) > a.max_skipped:
                    raise RuntimeError(f"more than {a.max_skipped} examples skipped; stopping") from e
                continue
            acc_loss += loss.item()
            acc_tok += batch["input_ids"].shape[1]
            acc_n += 1
        if acc_n == 0:
            continue
        for p in params:  # average over the examples that actually ran
            if p.grad is not None and acc_n != a.grad_accum:
                p.grad.mul_(a.grad_accum / acc_n)
        gnorm = torch.nn.utils.clip_grad_norm_(params, a.grad_clip).item()
        if not math.isfinite(gnorm):
            raise FloatingPointError(f"gradient norm is {gnorm} at step {step}")
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total_steps, warmup, a.lr)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        run_loss += acc_loss / acc_n
        run_tok += acc_tok
        n_log += 1

        if step % a.log_every == 0 or item >= n_items:
            now = time.time()
            rate = (item - items_at_start) / (now - t_start)  # examples/s since this (re)start
            rec_ = {"step": step, "of": total_steps, "example": item, "loss": run_loss / n_log, "grad_norm": gnorm,
                    "lr": opt.param_groups[0]["lr"], "tok_per_s": run_tok / (now - t0), "peak_gb": peak_gb(),
                    "eta_h": (n_items - item) / max(rate, 1e-9) / 3600, "time": now}
            print(json.dumps({k: float(f"{v:.4g}") if isinstance(v, float) and k != "time" else v
                              for k, v in rec_.items()}), flush=True)
            log.write(json.dumps(rec_) + "\n"); log.flush()
            history.append(round(rec_["loss"], 4))
            status.update(step=step, percent=round(100 * item / n_items, 2), loss=round(rec_["loss"], 4),
                          recent_losses=history[-10:], grad_norm=round(gnorm, 3), lr=rec_["lr"],
                          tok_per_s=round(rec_["tok_per_s"]), peak_gpu_gb=round(rec_["peak_gb"], 2),
                          eta_hours=round(rec_["eta_h"], 2), skipped=len(skipped),
                          updated=time.strftime("%Y-%m-%d %H:%M:%S"))
            write_json_atomic(status_path, status)
            t0, run_loss, run_tok, n_log = now, 0.0, 0, 0
        if step % a.save_every == 0 or item >= n_items:
            if val and (step % a.eval_every == 0 or item >= n_items):
                vl = eval_loss(model, processor, val, a.loss_chunk)
                print(json.dumps({"step": step, "val_loss": round(vl, 4)}), flush=True)
                log.write(json.dumps({"step": step, "val_loss": vl, "time": time.time()}) + "\n"); log.flush()
                status.setdefault("val_losses", []).append([step, round(vl, 4)])
                if vl < best:
                    best = vl
                    save_adapter_atomic(model, os.path.join(a.out, "best_val_loss"))
                    status.update(best_val_loss=round(vl, 4), best_val_step=step)
            checkpoint()
            write_json_atomic(status_path, status)
        if os.path.exists(os.path.join(a.out, "STOP")):  # stop.sh: save and exit cleanly
            checkpoint()
            os.remove(os.path.join(a.out, "STOP"))
            status.update(state="stopped", stopped=time.strftime("%Y-%m-%d %H:%M:%S"))
            write_json_atomic(status_path, status)
            print(f"STOPPED at step {step} on request; ./train.sh resumes from here", flush=True)
            return
    status.update(state="finished", finished=time.strftime("%Y-%m-%d %H:%M:%S"), percent=100.0)
    write_json_atomic(status_path, status)
    with open(os.path.join(a.out, "DONE"), "w") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    print("DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local model folder (see download_models.sh)")
    ap.add_argument("--quant4", action="store_true", help="4-bit NF4 language model (QLoRA)")
    ap.add_argument("--no-quant4", dest="quant4", action="store_false", help="bf16 model (overrides --quant4)")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None, help="records for validation loss (picks best_val_loss)")
    ap.add_argument("--val-limit", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N records (for tests)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--loss-chunk", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=5, help="optimizer steps between progress lines")
    ap.add_argument("--save-every", type=int, default=50, help="steps between checkpoints (resume points)")
    ap.add_argument("--eval-every", type=int, default=200, help="steps between validation-loss checks")
    ap.add_argument("--keep-every", type=int, default=400, help="also keep a permanent copy every N steps (0: never)")
    ap.add_argument("--max-skipped", type=int, default=50, help="stop if more examples than this are skipped")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="ignore OUT/latest and start over")
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
