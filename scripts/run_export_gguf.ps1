Param(
  [string]$MergedDir = "artifacts/merged",
  [string]$OutDir = "artifacts/gguf",
  [string]$Quant = "q4_0"
)

$ErrorActionPreference = "Stop"

Write-Host "Exporting GGUF with llama.cpp..."
wsl -d Ubuntu -- bash -lc "bash /mnt/s/Code\ Projects/FLUXMind/scripts/export_gguf.sh /mnt/s/Code\ Projects/FLUXMind/$MergedDir /mnt/s/Code\ Projects/FLUXMind/$OutDir $Quant"
