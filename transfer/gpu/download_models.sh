#!/usr/bin/env bash
# Download the two models (public, Apache-2.0, no login needed) at the exact revisions tested.
#   ./download_models.sh          both (about 13.5 GB)
#   ./download_models.sh 4b       only 4B (about 9 GB)
#   ./download_models.sh 2b       only 2B (about 4.6 GB)
# Interrupted downloads resume when re-run.
set -euo pipefail
cd "$(dirname "$0")"
HF=.venv/bin/hf
which="${1:-both}"
if [ "$which" = "both" ] || [ "$which" = "4b" ]; then
  $HF download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir models/qwen3.5-4b
fi
if [ "$which" = "both" ] || [ "$which" = "2b" ]; then
  $HF download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --local-dir models/qwen3.5-2b
fi
du -sh models/* 2>/dev/null
