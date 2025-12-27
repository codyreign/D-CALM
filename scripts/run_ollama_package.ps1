Param(
  [string]$ModelName = "fluxmind",
  [string]$GgufPath = "artifacts/gguf/model.q4_0.gguf",
  [string]$ModelfilePath = "artifacts/gguf/Modelfile"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $GgufPath)) {
  $fallback = "artifacts\\gguf\\model.f16.gguf"
  if (Test-Path $fallback) {
    Write-Host "GGUF not found: $GgufPath"
    Write-Host "Falling back to: $fallback"
    $GgufPath = $fallback
  } else {
    throw "GGUF not found: $GgufPath (and no model.f16.gguf fallback)"
  }
}

function Normalize-PathForOllama {
  Param([string]$Path)
  $full = (Resolve-Path $Path).Path
  return $full -replace "\\\\","/"
}

$ModelName = $ModelName.ToLowerInvariant()
if ($ModelName -notmatch "^[a-z0-9][a-z0-9._-]*$") {
  throw "Invalid model name: $ModelName (use lowercase letters, digits, ., _, -)"
}

$ggufForOllama = Normalize-PathForOllama -Path $GgufPath
$modelfile = @"
FROM $ggufForOllama

PARAMETER temperature 0.7
PARAMETER top_p 0.9
SYSTEM You are a helpful assistant.
"@

Set-Content -Path $ModelfilePath -Value $modelfile

Write-Host "Creating Ollama model: $ModelName"
ollama.exe create $ModelName -f $ModelfilePath
