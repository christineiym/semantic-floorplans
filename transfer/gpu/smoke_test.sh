#!/usr/bin/env bash
# 5-10 minute end-to-end test on the real data before the long run: trains 12 optimizer steps on 48
# examples, saves and checks a checkpoint, resumes from it, and writes one answer with predict.py.
# Uses runs/smoke and preds_smoke/ (deleted and recreated each time); the real run is not touched.
set -euo pipefail
cd "$(dirname "$0")"
if [ -f runs/lora_4b/train.pid ] && kill -0 "$(cat runs/lora_4b/train.pid)" 2>/dev/null; then
  echo "The real training is running; don't run the smoke test at the same time."; exit 1
fi
rm -rf runs/smoke preds_smoke
PY=.venv/bin/python
COMMON=(--model models/qwen3.5-4b --quant4 --train data/train/train.jsonl --val data/val/val.jsonl
        --out runs/smoke --limit 48 --grad-accum 4 --log-every 2 --save-every 4 --eval-every 4 --val-limit 4 --keep-every 0)
echo "== 1/3 train 8 steps (stops itself), then check the checkpoint"
$PY -u train_lora.py "${COMMON[@]}" --epochs 0.67
[ -f runs/smoke/latest/adapter_config.json ] && [ -f runs/smoke/latest/optimizer.pt ] || { echo "SMOKE TEST FAILED: no checkpoint"; exit 1; }
echo "== 2/3 resume and finish (steps 9-12)"
$PY -u train_lora.py "${COMMON[@]}" --epochs 1.0 2>&1 | tee runs/smoke/resume.log
grep -q "RESUMED from step" runs/smoke/resume.log || { echo "SMOKE TEST FAILED: did not resume"; exit 1; }
[ -f runs/smoke/DONE ] || { echo "SMOKE TEST FAILED: no DONE marker"; exit 1; }
echo "== 3/3 predict one validation image (300 tokens max)"
$PY -u predict.py --adapter runs/smoke/latest --items data/val/items.csv --out preds_smoke/val.csv --limit 1 --max-new-tokens 300
[ "$(wc -l < preds_smoke/val.csv)" -ge 2 ] || { echo "SMOKE TEST FAILED: no prediction written"; exit 1; }
echo
echo "SMOKE TEST PASSED. Start the real run with ./train.sh"
