#!/usr/bin/env bash
set -euo pipefail
cd /mnt/s/Code\ Projects/FLUXMind
.venv/bin/python scripts/train_qlora.py \
  --dataset data/processed/plan_triples.jsonl \
  --output_dir artifacts/qlora_quick \
  --max_seq_length 1024 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_steps 50 \
  --logging_steps 5 \
  --save_steps 25
