"""LoRA fine-tuning of Qwen3.5 (4B or 2B) on floor-plan -> JSON records, on one NVIDIA GPU.

Written for small cards (RTX 3080, 10 GB):
  * --quant4 loads the language model in 4-bit NF4 (QLoRA); the vision tower and embeddings stay bf16
  * gradient checkpointing on the language model
  * the loss is computed in chunks over answer tokens only, so the full (sequence x 248k vocab)
    logits tensor is never built; this is what lets ~6k-token examples fit
  * the vision tower is frozen; LoRA goes on every language-model attention / linear-attention / MLP projection

Records are sightline SFT JSONL lines: {"messages": [system, user, assistant], "images": [path]}.
Relative image paths are resolved against the JSONL file's folder.

The chat format is the model's own template with enable_thinking=False, i.e. the assistant turn starts
with an empty <think></think> block -- exactly what inference renders, so training and serving match.
Only the answer and its <|im_end|> are trained on.

This file is imported by probe.py; it is also the full trainer:
    python train_lora.py --model models/qwen3.5-4b --quant4 --train data/train.jsonl --out runs/lora_4b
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


@torch.no_grad()
def eval_loss(model, processor, recs, chunk=512) -> float:
    model.eval()
    tot, n = 0.0, 0
    for r in recs:
        loss, k = forward_loss(model, encode(r, processor), chunk)
        tot += loss.item() * k
        n += k
    model.train()
    return tot / max(n, 1)


def train(a):
    torch.manual_seed(a.seed)
    model, processor = load_model(a.model, a.quant4, a.lora_r, a.lora_alpha, adapter=a.resume_adapter)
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

    os.makedirs(a.out, exist_ok=True)
    state_path = os.path.join(a.out, "trainer_state.pt")
    step, item = 0, 0
    if a.resume_adapter and os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        opt.load_state_dict(st["opt"])
        step, item = st["step"], st["item"]
        print(f"resumed at step {step} (item {item})", flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    model.train()
    t0, run_loss, run_tok, best = time.time(), 0.0, 0, float("inf")
    while item < n_items:
        opt.zero_grad(set_to_none=True)
        acc_loss, acc_tok = 0.0, 0
        for _ in range(a.grad_accum):
            if item >= n_items:
                break
            batch = encode(recs[order[item]], processor)
            loss, k = forward_loss(model, batch, a.loss_chunk)
            (loss / a.grad_accum).backward()
            acc_loss += loss.item()
            acc_tok += batch["input_ids"].shape[1]
            item += 1
        gnorm = torch.nn.utils.clip_grad_norm_(params, a.grad_clip).item()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total_steps, warmup, a.lr)
        opt.step()
        step += 1
        run_loss += acc_loss / a.grad_accum
        run_tok += acc_tok
        if step % a.log_every == 0 or item >= n_items:
            dt = time.time() - t0
            rec = {"step": step, "of": total_steps, "item": item, "loss": run_loss / a.log_every,
                   "grad_norm": gnorm, "lr": opt.param_groups[0]["lr"], "tok_per_s": run_tok / dt,
                   "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                   "eta_h": (n_items - item) * (dt / max(1, a.log_every * a.grad_accum)) / 3600}
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            t0, run_loss, run_tok = time.time(), 0.0, 0
        if step % a.save_every == 0 or item >= n_items:
            ck = os.path.join(a.out, f"step_{step:06d}")
            model.save_pretrained(ck)
            torch.save({"opt": opt.state_dict(), "step": step, "item": item}, state_path)
            model.save_pretrained(os.path.join(a.out, "latest"))
            if val:
                vl = eval_loss(model, processor, val, a.loss_chunk)
                print(json.dumps({"step": step, "val_loss": round(vl, 4)}), flush=True)
                log.write(json.dumps({"step": step, "val_loss": vl}) + "\n"); log.flush()
                if vl < best:
                    best = vl
                    model.save_pretrained(os.path.join(a.out, "best_val_loss"))
    print("done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local model folder (see download_models.sh)")
    ap.add_argument("--quant4", action="store_true", help="4-bit NF4 language model (QLoRA)")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--val-limit", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N records")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--loss-chunk", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--resume-adapter", default=None, help="folder of a saved adapter (e.g. OUT/latest) to resume")
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
