Param(
  [string]$ModelName = "fluxmind"
)

$ErrorActionPreference = "Stop"

Write-Host "Running Ollama model: $ModelName"
ollama.exe run $ModelName
