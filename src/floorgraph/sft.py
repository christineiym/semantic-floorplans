"""
Export fine-tuning data from a generator CSV: one example per image, the image plus
the benchmark prompt as input and the ground-truth task JSON as the target (with
type_confidence added and "unknown" rooms relabeled; see sft_target).

Format ("messages" + "images", with an <image> placeholder) is what LLaMA-Factory's
sharegpt/openai loaders and ms-swift accept for Qwen-VL-style models; adjust the
writer if your trainer wants something else.
"""
from __future__ import annotations

import json

import pandas as pd

from floorgraph.prompts import SYSTEM_PROMPT, USER_PROMPT
from floorgraph.schema import DEFAULT_NODE_TYPE, UNKNOWN_TYPE

# Targets for rooms that are "unknown" in ground truth (CubiCasa "Undefined"): the prompt asks
# for a visual type, which the annotation does not have, so train on the generic type with a low
# confidence (decision of 2026-12-22, "option A"). Known types train at full confidence.
UNKNOWN_TARGET_TYPE = DEFAULT_NODE_TYPE
UNKNOWN_TARGET_CONFIDENCE = 0.3
KNOWN_TARGET_CONFIDENCE = 1.0


def sft_target(task: dict, unknown_type: str = UNKNOWN_TARGET_TYPE, unknown_conf: float = UNKNOWN_TARGET_CONFIDENCE,
               known_conf: float = KNOWN_TARGET_CONFIDENCE) -> dict:
    """Ground-truth task JSON -> training target in the prompt's output format (adds type_confidence).

    Relabeled rooms are renamed to match the prompt's <type>_<n> ids (numbered after the existing
    ones of that type), and every link to them is rewritten.
    """
    taken = {r["id"] for r in task["rooms"]}
    n = sum(1 for r in task["rooms"] if r["type"] == unknown_type)
    rename = {}
    for r in task["rooms"]:
        if r["type"] == UNKNOWN_TYPE:
            n += 1
            while f"{unknown_type}_{n}" in taken:
                n += 1
            rename[r["id"]] = f"{unknown_type}_{n}"
            taken.add(rename[r["id"]])

    def link(l: str) -> str:
        bar = "|" if l.startswith("|") else ""
        return bar + rename.get(l[len(bar):], l[len(bar):])

    rooms = []
    for r in task["rooms"]:
        unknown = r["type"] == UNKNOWN_TYPE
        out = {"id": rename.get(r["id"], r["id"]), "type": unknown_type if unknown else r["type"],
               "type_confidence": unknown_conf if unknown else known_conf}
        for k, v in r.items():
            if k == "sides":
                out["sides"] = [{**s, "links": [link(l) for l in s["links"]]} for s in v]
            elif k not in ("id", "type", "type_confidence"):
                out[k] = v
        rooms.append(out)
    return {"rooms": rooms}


def export_sft(generator_csv: str, out_jsonl: str, system_prompt: str = SYSTEM_PROMPT,
               user_prompt: str = USER_PROMPT, max_tokens: int | None = None, tokenizer: str | None = None,
               patch_px: int = 32) -> int:
    """Write one record per image. With `max_tokens` and `tokenizer`, drop records whose total length
    (prompt + image tokens + answer) would exceed `max_tokens`: truncating them would teach the model
    to stop mid-JSON. Image tokens are estimated as ceil(h/patch_px) * ceil(w/patch_px) + 2 (Qwen3.5:
    16 px patches merged 2x2). Dropped records go to <out_jsonl>.dropped.json."""
    df = pd.read_csv(generator_csv).drop_duplicates("img_index")
    tok = prompt_len = None
    if max_tokens:
        from PIL import Image
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer)
        ids = tok.apply_chat_template([{"role": "system", "content": system_prompt},
                                       {"role": "user", "content": user_prompt}],
                                      tokenize=True, add_generation_prompt=True)
        prompt_len = len(ids["input_ids"] if hasattr(ids, "keys") else ids)
    n, dropped = 0, []
    with open(out_jsonl, "w") as fh:
        for _, r in df.iterrows():
            with open(r["gt_path"]) as g:
                target = sft_target(json.load(g))
            answer = json.dumps(target, separators=(",", ":"))
            if tok is not None:
                with Image.open(r["image_path"]) as im:
                    w, h = im.size
                total = (prompt_len + len(tok(answer, add_special_tokens=False)["input_ids"]) + 1
                         + -(-h // patch_px) * -(-w // patch_px) + 2)
                if total > max_tokens:
                    dropped.append({"img_index": int(r["img_index"]), "sample_id": r["sample_id"], "tokens": total})
                    continue
            rec = {"messages": [{"role": "system", "content": system_prompt},
                                {"role": "user", "content": "<image>" + user_prompt},
                                {"role": "assistant", "content": answer}],
                   "images": [r["image_path"]]}
            fh.write(json.dumps(rec) + "\n")
            n += 1
    if max_tokens:
        with open(out_jsonl + ".dropped.json", "w") as fh:
            json.dump(dropped, fh, indent=1)
    return n
