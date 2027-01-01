"""Write model drafts for every image in a folder that does not have one yet (Apple silicon, MLX).

    .venv-mlx/bin/python tools/annotator/draft.py --folder ~/floorplans_to_check

Uses the fine-tuned model converted for MLX, merged into a 4-bit-rounded base as in training
(checkpoints/qwen3.5-4b-floorplan-nf4-mlx; scripts/merge_adapter.py --match-4bit). It scores like the 3080 model on the
test set; the older plain merge (checkpoints/qwen3.5-4b-floorplan-mlx) scores lower (reports/mac_vs_3080.md).
Each image is shrunk to 1,024 px on its long side first, the size the model was trained on. Drafts go to
<folder>/annotations/<name>.draft.json. About 1.5-2 minutes per image on an M3 Pro. Safe to stop and re-run:
images that already have a draft are skipped (use --redo to replace them).
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
IMG_EXT = (".png", ".jpg", ".jpeg")


def first_json(raw):
    s = re.sub(r"```(?:json)?", "", raw or "")
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[min(starts):])
    except json.JSONDecodeError:
        return None
    if isinstance(obj, list):
        obj = {"rooms": obj}
    return obj if isinstance(obj, dict) and isinstance(obj.get("rooms"), list) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "checkpoints", "qwen3.5-4b-floorplan-nf4-mlx"))
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=6500)
    ap.add_argument("--redo", action="store_true", help="replace existing drafts")
    a = ap.parse_args()
    from PIL import Image
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from floorgraph.prompts import SYSTEM_PROMPT, USER_PROMPT

    folder = os.path.abspath(os.path.expanduser(a.folder))
    ann = os.path.join(folder, "annotations")
    os.makedirs(ann, exist_ok=True)
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT) and not f.startswith("."))
    todo = [n for n in names if a.redo or not os.path.exists(os.path.join(ann, os.path.splitext(n)[0] + ".draft.json"))]
    print(f"{len(names)} images, {len(todo)} need a draft", flush=True)
    if not todo:
        return
    model, processor = load(a.model)
    config = model.config if isinstance(model.config, dict) else model.config.__dict__
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": USER_PROMPT}]
    prompt = apply_chat_template(processor, config, messages, num_images=1, enable_thinking=False)
    with tempfile.TemporaryDirectory() as tmp:
        for i, n in enumerate(todo, 1):
            im = Image.open(os.path.join(folder, n)).convert("RGB")
            scale = a.max_side / max(im.size)
            if scale < 1:
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
            small = os.path.join(tmp, "in.png")
            im.save(small)
            t0 = time.time()
            res = generate(model, processor, prompt, image=[small], max_tokens=a.max_tokens, temperature=0.0)
            dt = time.time() - t0
            ntok = getattr(res, "generation_tokens", 0)
            finish = "length" if ntok >= a.max_tokens else "stop"
            task = None if finish == "length" else first_json(res.text)
            out = {"image": n, "model": os.path.basename(a.model.rstrip("/")), "raw": res.text, "task": task,
                   "finish_reason": finish, "generation_tokens": ntok, "seconds": round(dt, 1),
                   "created": time.strftime("%Y-%m-%d %H:%M:%S"), "input_size": list(im.size)}
            tmpf = os.path.join(ann, os.path.splitext(n)[0] + ".draft.json.tmp")
            with open(tmpf, "w") as fh:
                json.dump(out, fh, indent=1)
            os.replace(tmpf, tmpf[:-4])
            rooms = len(task["rooms"]) if task else 0
            note = "" if task else ("  CUT OFF (looped): draft is empty" if finish == "length" else "  no usable JSON: draft is empty")
            print(f"[{i}/{len(todo)}] {n}: {rooms} rooms, {ntok} tokens, {dt:.0f}s{note}", flush=True)


if __name__ == "__main__":
    main()
