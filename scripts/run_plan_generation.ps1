Param(
  [int]$MaxSamples = 200,
  [int]$Timeout = 600,
  [int]$LogEvery = 1,
  [string]$InputPath = "data\\raw\\instruct.jsonl",
  [string]$OutputPath = "data\\processed\\plan_only.jsonl"
)

$ErrorActionPreference = "Stop"

Write-Host "Generating plan-only dataset..."
Write-Host "Input:  $InputPath"
Write-Host "Output: $OutputPath"

python -u scripts\generate_plans_only.py `
  --in $InputPath `
  --out $OutputPath `
  --max_samples $MaxSamples `
  --timeout $Timeout `
  --log_every $LogEvery
