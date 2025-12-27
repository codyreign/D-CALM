Param(
  [string]$BaseModel = "Qwen/Qwen2.5-7B-Instruct",
  [string]$LoraDir = "artifacts/qlora",
  [string]$OutDir = "artifacts/merged"
)

$ErrorActionPreference = "Stop"

Write-Host "Merging LoRA into base model..."
wsl -d Ubuntu -- bash -lc "cd /mnt/s/Code\ Projects/FLUXMind && .venv/bin/python scripts/merge_lora.py --base_model $BaseModel --lora_dir $LoraDir --out_dir $OutDir"
