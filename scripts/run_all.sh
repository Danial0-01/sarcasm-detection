#!/usr/bin/env bash
# Full pipeline. Run from the repo root (GPU strongly recommended for step 3).
set -euo pipefail
python -m src.data
python -m src.baseline
python -m src.bert_finetune --save_model --seeds 42   # first seed also saved for predict.py
python -m src.bert_finetune --seeds 13 87 123 2024
python -m src.evaluate
python -m src.significance
python -m src.error_analysis
