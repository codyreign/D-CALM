Param(
  [string]$Dataset = "data/processed/plan_only.jsonl",
  [string]$OutDir = "artifacts/fluxplanner",
  [int]$LatentLen = 8,
  [int]$LatentDim = 256,
  [int]$BatchSize = 4,
  [int]$Epochs = 3,
  [int]$MaxPromptLen = 256,
  [int]$MaxPlanLen = 512,
  [int]$SaveEvery = 100
)

$ErrorActionPreference = "Stop"

Write-Host "Training FluxPlanner (diffusion planner) in WSL..."
wsl -d Ubuntu -- bash -lc "cd /mnt/s/Code\ Projects/FLUXMind && .venv/bin/python scripts/train_fluxplanner.py --dataset $Dataset --out_dir $OutDir --latent_len $LatentLen --latent_dim $LatentDim --batch_size $BatchSize --epochs $Epochs --max_prompt_len $MaxPromptLen --max_plan_len $MaxPlanLen --save_every $SaveEvery"
