"""
sightline Model subclasses.

OpenRouterModel  OpenAI-compatible chat completions via OpenRouter, with per-request
                 token and cost logging to a JSONL side file (sightline's run_test
                 output CSV keeps its usual columns).
OracleModel      Offline baseline that answers with the ground truth, optionally
                 corrupted. Used to check the pipeline end to end and that the
                 grader's scores fall as the answers get worse.

Note: sightline.models imports both `ollama` and `openai` at class-definition time,
so install sightline with both extras: pip install "sightline[ollama,openai]".
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import random
import time
from datetime import datetime

from sightline.models import Model

from floorgraph.schema import DIRECTIONS, VISUAL_TYPES, EXTERIOR, UNKNOWN_TYPE


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class OpenRouterModel(Model):
    def __init__(self, model_type: str, timeout_sec=180, pool_size=1, api_key: str | None = None,
                 base_url: str = "https://openrouter.ai/api/v1", usage_log: str | None = None,
                 max_tokens: int = 8192, json_mode: bool = True, retries: int = 2):
        super().__init__(model_type, timeout_sec, pool_size)
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENROUTER_API_KEY"), base_url=base_url,
                              timeout=timeout_sec)
        self.usage_log = usage_log
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.retries = retries

    def basic_single_request(self, user_prompt, system_prompt=None, temperature=None, image_list=[],
                             complete_res_to_stdout=False):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        content = [{"type": "text", "text": user_prompt}]
        for img in image_list or []:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}})
        messages.append({"role": "user", "content": content})

        kwargs = dict(model=self.model_type, messages=messages, max_tokens=self.max_tokens,
                      extra_body={"usage": {"include": True}})
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        start = _now()
        err = None
        for attempt in range(self.retries + 1):
            try:
                res = self._client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # rate limits, provider hiccups, unsupported response_format
                err = e
                if "response_format" in str(e) and "response_format" in kwargs:
                    kwargs.pop("response_format")
                time.sleep(2 * (attempt + 1))
        else:
            end = _now()
            self._log({"start": start, "end": end, "error": repr(err)})
            return ("", start, end)
        end = _now()
        if complete_res_to_stdout:
            print(res)
        text = res.choices[0].message.content or ""
        u = getattr(res, "usage", None)
        self._log({"start": start, "end": end, "model": getattr(res, "model", self.model_type),
                   "prompt_tokens": getattr(u, "prompt_tokens", None),
                   "completion_tokens": getattr(u, "completion_tokens", None),
                   "cost": getattr(u, "cost", None) if u is not None else None,
                   "finish_reason": res.choices[0].finish_reason})
        return (text, start, end)

    def _log(self, rec):
        if self.usage_log:
            with open(self.usage_log, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


def image_key(b64: str) -> str:
    return hashlib.sha1(b64.encode()).hexdigest()


class OracleModel(Model):
    """Answers with ground truth looked up by image content, corrupted by `noise` (0 = perfect)."""

    def __init__(self, generator_csv: str, noise: float = 0.0, seed: int = 0, wrap_in_prose: bool = True):
        super().__init__(f"oracle@{noise}", 0, 1)
        import pandas as pd
        df = pd.read_csv(generator_csv).drop_duplicates("image_path")
        self.answers = {}
        for _, r in df.iterrows():
            with open(r["image_path"], "rb") as fh:
                key = image_key(base64.b64encode(fh.read()).decode())
            with open(r["gt_path"]) as fh:
                self.answers[key] = json.load(fh)
        self.noise = noise
        self.rng = random.Random(seed)
        self.wrap = wrap_in_prose

    def basic_single_request(self, user_prompt, system_prompt=None, temperature=None, image_list=[],
                             complete_res_to_stdout=False):
        start = _now()
        task = self.answers.get(image_key(image_list[0])) if image_list else None
        if task is None:
            return ("I could not read the image.", start, _now())
        out = corrupt(task, self.noise, self.rng)
        text = json.dumps(out)
        if self.wrap:
            text = f"Here is the graph:\n```json\n{text}\n```"
        return (text, start, _now())


def corrupt(task: dict, p: float, rng: random.Random) -> dict:
    """Apply independent errors, each with probability p: drop rooms, jitter polygons, mislabel types,
    drop links, flip door/open, rotate side directions, shuffle link order within a side.

    Every room gets a type_confidence: 1.0 when the type is ground truth (0.0 for rooms that are
    "unknown" in ground truth, which the oracle cannot identify), lower when noise touched it.
    """
    t = copy.deepcopy(task)
    for r in t["rooms"]:
        r.setdefault("type_confidence", 0.0 if r.get("type") == UNKNOWN_TYPE else 1.0)
    if p <= 0:
        return t
    rooms = [r for r in t["rooms"] if rng.random() >= p * 0.5]
    for r in rooms:
        jit = int(60 * p)
        r["polygon"] = [[x + rng.randint(-jit, jit), y + rng.randint(-jit, jit)] for x, y in r["polygon"]]
        if rng.random() < p:
            r["type"] = rng.choice(VISUAL_TYPES)
            r["type_confidence"] = round(rng.uniform(0.2, 0.8), 2)
        elif r["type"] != UNKNOWN_TYPE:
            r["type_confidence"] = round(1.0 - 0.5 * p * rng.random(), 2)
        for s in r["sides"]:
            links = []
            for l in s["links"]:
                if rng.random() < p * 0.5:
                    continue
                if rng.random() < p * 0.3 and not l.endswith(EXTERIOR):
                    l = l[1:] if l.startswith("|") else "|" + l
                links.append(l)
            if rng.random() < p:
                rng.shuffle(links)
            s["links"] = links
            if rng.random() < p * 0.5:
                i = DIRECTIONS.index(s["dir"])
                s["dir"] = DIRECTIONS[(i + rng.choice([-2, -1, 1, 2])) % 8]
    t["rooms"] = rooms
    return t
