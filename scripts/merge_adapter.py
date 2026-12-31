"""Fold a LoRA adapter into the full-precision base model and save a standalone model folder.

    python scripts/merge_adapter.py --base checkpoints/qwen3.5-4b --adapter runs/lora_4b/best_val_loss \
        --out checkpoints/qwen3.5-4b-floorplan

Runs on the CPU in bf16 (about 9 GB of memory, a few minutes). The adapter was trained against a 4-bit (NF4) copy of the
base model; folding it into the bf16 weights is standard practice but can shift outputs slightly, so compare the merged
model's answers with the original ones before relying on it (scripts/check_local_model.py).
The output folder can then be converted for MLX:
    .venv-mlx/bin/python -m mlx_vlm.convert --hf-path checkpoints/qwen3.5-4b-floorplan --mlx-path checkpoints/qwen3.5-4b-floorplan-mlx
"""
import argparse
import glob
import os
import shutil

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/qwen3.5-4b")
    ap.add_argument("--adapter", default="runs/lora_4b/best_val_loss")
    ap.add_argument("--out", default="checkpoints/qwen3.5-4b-floorplan")
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.base, dtype=torch.bfloat16, device_map="cpu")
    before = {k: v.clone() for k, v in model.state_dict().items() if "layers.0.mlp.down_proj" in k}
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload()
    after = {k: v for k, v in model.state_dict().items() if "layers.0.mlp.down_proj" in k}
    changed = [k for k in before if k in after and not torch.equal(before[k], after[k])]
    print(f"merged; sample layer changed: {bool(changed)} ({changed[:1]})")
    if not changed:
        raise SystemExit("the adapter did not change the weights: check the adapter path and target modules")
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
    AutoProcessor.from_pretrained(a.base).save_pretrained(a.out)
    # keep any extra config files the base ships (chat template, generation config, ...)
    for f in glob.glob(os.path.join(a.base, "*.json")) + glob.glob(os.path.join(a.base, "*.jinja")):
        dst = os.path.join(a.out, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst)
    with open(os.path.join(a.out, "MERGED_FROM.txt"), "w") as fh:
        fh.write(f"base: {a.base}\nadapter: {a.adapter}\n")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
