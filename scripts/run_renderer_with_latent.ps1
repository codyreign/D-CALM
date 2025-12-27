Param(
  [string]$Dataset = "data/processed/plan_only.jsonl",
  [string]$PlannerDir = "artifacts/fluxplanner",
  [string]$OutputDir = "artifacts/renderer_with_latent",
  [int]$MaxSeqLength = 1024,
  [int]$PrefixLen = 16,
  [int]$Epochs = 1,
  [int]$GradAccum = 8,
  [int]$LogSteps = 5,
  [double]$Lr = 5e-5,
  [double]$MaxGradNorm = 1.0
)

$ErrorActionPreference = "Stop"

Write-Host "Training Renderer with plan latents in WSL..."
wsl -d Ubuntu -- bash -lc "cd /mnt/s/Code\ Projects/FLUXMind && .venv/bin/python scripts/train_renderer_with_latent.py --dataset $Dataset --planner_dir $PlannerDir --output_dir $OutputDir --max_seq_length $MaxSeqLength --prefix_len $PrefixLen --epochs $Epochs --grad_accum $GradAccum --log_steps $LogSteps --lr $Lr --max_grad_norm $MaxGradNorm"
