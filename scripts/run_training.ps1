Param(
  [int]$MaxSeqLength = 1024,
  [int]$BatchSize = 1,
  [int]$GradAccum = 8,
  [int]$Epochs = 1,
  [int]$EvalSteps = 50,
  [int]$LogSteps = 5,
  [int]$SaveSteps = 100,
  [string]$TrainPath = "data/processed/train.jsonl",
  [string]$EvalPath = "data/processed/eval.jsonl",
  [string]$OutputDir = "artifacts/qlora"
)

$ErrorActionPreference = "Stop"

Write-Host "Splitting dataset for train/eval..."
wsl -d Ubuntu -- bash -lc "cd /mnt/s/Code\ Projects/FLUXMind && .venv/bin/python scripts/split_dataset.py --in data/processed/plan_only.jsonl --train_out data/processed/train.jsonl --eval_out data/processed/eval.jsonl --eval_ratio 0.02"

Write-Host "Starting QLoRA training in WSL..."
wsl -d Ubuntu -- bash -lc "cd /mnt/s/Code\ Projects/FLUXMind && .venv/bin/python scripts/train_qlora.py --dataset $TrainPath --eval_dataset $EvalPath --output_dir $OutputDir --max_seq_length $MaxSeqLength --per_device_train_batch_size $BatchSize --gradient_accumulation_steps $GradAccum --num_train_epochs $Epochs --eval_steps $EvalSteps --logging_steps $LogSteps --save_steps $SaveSteps"
