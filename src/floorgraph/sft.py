"""
Export fine-tuning data from a generator CSV: one example per image, the image plus
the benchmark prompt as input and the ground-truth task JSON as the target.

Format ("messages" + "images", with an <image> placeholder) is what LLaMA-Factory's
sharegpt/openai loaders and ms-swift accept for Qwen-VL-style models; adjust the
writer if your trainer wants something else.
"""
from __future__ import annotations

import json

import pandas as pd

from floorgraph.prompts import SYSTEM_PROMPT, USER_PROMPT


def export_sft(generator_csv: str, out_jsonl: str, system_prompt: str = SYSTEM_PROMPT,
               user_prompt: str = USER_PROMPT) -> int:
    df = pd.read_csv(generator_csv).drop_duplicates("img_index")
    n = 0
    with open(out_jsonl, "w") as fh:
        for _, r in df.iterrows():
            with open(r["gt_path"]) as g:
                target = json.load(g)
            rec = {"messages": [{"role": "system", "content": system_prompt},
                                {"role": "user", "content": "<image>" + user_prompt},
                                {"role": "assistant", "content": json.dumps(target, separators=(",", ":"))}],
                   "images": [r["image_path"]]}
            fh.write(json.dumps(rec) + "\n")
            n += 1
    return n
