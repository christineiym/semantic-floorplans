"""
End-to-end CLI.

  # 0. (no dataset at hand) write synthetic CubiCasa-format samples
  python scripts/run_benchmark.py synth --root data/synthetic_cubicasa --n 60

  # 1. sample + render the benchmark from a CubiCasa5K root (folder with train/val/test.txt)
  python scripts/run_benchmark.py generate --root /data/cubicasa5k --split test --reps 10 --out runs/test

  # 2. run a model (writes runs/test/out_<name>.csv; OpenRouter also logs tokens/cost)
  python scripts/run_benchmark.py run --out runs/test --model openrouter:qwen/qwen2.5-vl-72b-instruct
  python scripts/run_benchmark.py run --out runs/test --model ollama:qwen2.5vl:7b
  python scripts/run_benchmark.py run --out runs/test --model oracle:0.2

  # 3. grade (per-image CSV + summary by difficulty x render style; per-room CSV with the model's
  #    visual type and confidence for every matched room; .bl files for predictions)
  python scripts/run_benchmark.py grade --out runs/test --model oracle:0.2

  # fine-tuning data: every train sample x {original, clean} x {id, r90, r180, r270, mirror}
  python scripts/run_benchmark.py export-train --root /data/cubicasa5k --split train --out runs/train
  python scripts/run_benchmark.py sft --out runs/train
"""
import argparse
import json
import os
import re

from sightline.characteristics import CategoricalCharacteristic, DiscreteRangeCharacteristic
from sightline.generators import FIELD_DEFAULT, FIELD_SYSTEMATIC, FIELD_RANDOM, SCOPE_IMAGE


def _slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def cmd_synth(a):
    from floorgraph.synth import write_dataset
    write_dataset(a.root, a.n, seed=a.seed)
    print(f"wrote {a.n} synthetic samples to {a.root}")


DEFAULT_EXCLUSIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "exclusions.csv")


def load_exclusions(path):
    """Sample folders listed in an exclusions CSV (column "sample"); none if path is "" or "none"."""
    if not path or path.lower() == "none":
        return set()
    import pandas as pd
    return set(pd.read_csv(path)["sample"])


def cmd_generate(a):
    from floorgraph.generator import CubiCasaGenerator, DIFFICULTY_BINS
    exclude = load_exclusions(a.exclude)
    gen = CubiCasaGenerator(a.root, split=a.split, seed=a.seed, limit=a.limit, exclude=exclude)
    diffs = [d for d in a.difficulties.split(",") if gen.pool.get(d)]
    chars = {
        FIELD_DEFAULT: [DiscreteRangeCharacteristic("max_side", 512, 2048, 256, default=a.max_side, scope=SCOPE_IMAGE)],
        FIELD_SYSTEMATIC: [CategoricalCharacteristic("difficulty", diffs, default=diffs[0], scope=SCOPE_IMAGE),
                           CategoricalCharacteristic("render_style", a.styles.split(","), default="original",
                                                     scope=SCOPE_IMAGE)],
        FIELD_RANDOM: [],
    }
    reps = a.reps
    if a.reps_cap_to_pool:  # don't reuse samples within a difficulty bin
        reps = min(reps, min(len(gen.pool[d]) for d in diffs))
    os.makedirs(a.out, exist_ok=True)
    gen.generate_dataset(a.out, os.path.join(a.out, "items.csv"), pair=False, repetitions_per_combination=reps,
                         characteristics=chars, step=[1, 1])
    with open(os.path.join(a.out, "skipped.json"), "w") as fh:
        json.dump(gen.skipped, fh, indent=1)


def make_model(spec, out):
    kind, _, name = spec.partition(":")
    if kind == "oracle":
        from floorgraph.models import OracleModel
        return OracleModel(os.path.join(out, "items.csv"), noise=float(name or 0))
    if kind == "openrouter":
        from floorgraph.models import OpenRouterModel
        return OpenRouterModel(name, usage_log=os.path.join(out, f"usage_{_slug(spec)}.jsonl"))
    if kind == "ollama":
        from sightline.models import OllamaModel
        return OllamaModel(name, timeout_sec=600)
    if kind == "openai":
        from sightline.models import OpenAIModel
        return OpenAIModel(name)
    raise SystemExit(f"unknown model spec {spec}")


def cmd_run(a):
    from floorgraph.prompts import SYSTEM_PROMPT, USER_PROMPT
    model = make_model(a.model, a.out)
    out_csv = os.path.join(a.out, f"out_{_slug(a.model)}.csv")
    model.run_test(os.path.join(a.out, "items.csv"), id_column="img_index", user_prompt=USER_PROMPT,
                   output_csv_path=out_csv, system_prompt=SYSTEM_PROMPT, temperature=a.temperature,
                   start_at_index=a.start, end_before_index=a.end, image_column="image_path", image_delimiter="|")
    print(f"wrote {out_csv}")


def cmd_grade(a):
    from floorgraph.grader import FloorGraphGrader
    from floorgraph.buildlang import task_to_buildlang
    from floorgraph.grader import is_cut_off, validate_task
    from sightline.graders import Grader
    import pandas as pd
    slug = _slug(a.model)
    out_csv = os.path.join(a.out, f"out_{slug}.csv")
    res, summ = FloorGraphGrader(a.iou).grade(out_csv, os.path.join(a.out, "items.csv"),
                                             out_csv=os.path.join(a.out, f"graded_{slug}.csv"),
                                             summary_csv=os.path.join(a.out, f"summary_{slug}.csv"),
                                             rooms_csv=os.path.join(a.out, f"rooms_{slug}.csv"),
                                             cutoff_csv=os.path.join(a.out, f"cutoff_{slug}.csv"))
    pred_dir = os.path.join(a.out, f"pred_{slug}")
    os.makedirs(pred_dir, exist_ok=True)
    for _, r in pd.read_csv(out_csv).drop_duplicates("id", keep="last").iterrows():
        raw = "" if pd.isna(r["raw_response"]) else str(r["raw_response"])
        task, _ = validate_task(Grader.response_to_JSON_object(raw) if raw and not is_cut_off(raw) else {})
        base = f"{int(r['id']):05d}"
        with open(os.path.join(pred_dir, base + ".json"), "w") as fh:
            json.dump(task, fh)
        with open(os.path.join(pred_dir, base + ".bl"), "w") as fh:
            fh.write(task_to_buildlang(task, building=f"pred_{base}"))
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print(summ)


def cmd_export_train(a):
    from floorgraph.export import export_train
    export_train(a.root, a.split, a.out, augments=a.augments.split(","), styles=a.styles.split(","),
                 max_side=a.max_side, exclude=load_exclusions(a.exclude), limit=a.limit, workers=a.workers)


def cmd_sft(a):
    from floorgraph.sft import export_sft
    n = export_sft(os.path.join(a.out, "items.csv"), os.path.join(a.out, "sft.jsonl"),
                   max_tokens=a.max_tokens, tokenizer=a.tokenizer)
    print(f"wrote {n} examples to {os.path.join(a.out, 'sft.jsonl')}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth"); s.add_argument("--root", required=True); s.add_argument("--n", type=int, default=60)
    s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_synth)
    s = sub.add_parser("generate"); s.add_argument("--root", required=True); s.add_argument("--split", default="test")
    s.add_argument("--out", required=True); s.add_argument("--reps", type=int, default=10)
    s.add_argument("--reps-cap-to-pool", action="store_true", default=True)
    s.add_argument("--difficulties", default="small,medium,large"); s.add_argument("--styles", default="original,clean")
    s.add_argument("--max-side", type=int, default=1024); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--exclude", default=DEFAULT_EXCLUSIONS,
                   help="CSV of samples to leave out (column 'sample'); 'none' to keep all")
    s.set_defaults(f=cmd_generate)
    s = sub.add_parser("run"); s.add_argument("--out", required=True); s.add_argument("--model", required=True)
    s.add_argument("--temperature", type=float, default=None); s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=None); s.set_defaults(f=cmd_run)
    s = sub.add_parser("grade"); s.add_argument("--out", required=True); s.add_argument("--model", required=True)
    s.add_argument("--iou", type=float, default=0.5); s.set_defaults(f=cmd_grade)
    s = sub.add_parser("export-train", help="every sample of a split, all styles and augmentations (training data)")
    s.add_argument("--root", required=True); s.add_argument("--split", default="train"); s.add_argument("--out", required=True)
    s.add_argument("--augments", default="id,r90,r180,r270,mx"); s.add_argument("--styles", default="original,clean")
    s.add_argument("--max-side", type=int, default=1024); s.add_argument("--limit", type=int, default=None)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--exclude", default=DEFAULT_EXCLUSIONS); s.set_defaults(f=cmd_export_train)
    s = sub.add_parser("sft"); s.add_argument("--out", required=True)
    s.add_argument("--max-tokens", type=int, default=None, help="drop records longer than this (needs --tokenizer)")
    s.add_argument("--tokenizer", default=None, help="folder or hub id of the fine-tuning model's tokenizer")
    s.set_defaults(f=cmd_sft)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
