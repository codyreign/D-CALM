# Training Guide

This guide lists the exact commands to generate data, train, export, and run.

## 1) Generate Plans (Windows)

```powershell
.\scripts\run_plan_generation.ps1 -MaxSamples 200 -LogEvery 1
```

## 2) Train Renderer (WSL via Windows wrapper)

```powershell
.\scripts\run_training.ps1 -MaxSeqLength 1024 -LogSteps 5
```

## 3) Merge LoRA and Export GGUF

```powershell
.\scripts\run_merge.ps1 -BaseModel Qwen/Qwen2.5-7B-Instruct -LoraDir artifacts/qlora -OutDir artifacts/merged
.\scripts\run_export_gguf.ps1 -MergedDir artifacts/merged -OutDir artifacts/gguf -Quant q4_0
```

## 4) Train FluxPlanner (Diffusion Planner)

```powershell
.\scripts\run_fluxplanner_training.ps1 -Dataset data/processed/plan_only.jsonl -OutDir artifacts/fluxplanner
```

Optional early-stop target (small data):

```powershell
wsl -d Ubuntu -- bash -lc "cd /mnt/s/Code\ Projects/D-CALM && .venv/bin/python scripts/train_fluxplanner.py --dataset data/processed/plan_only.jsonl --out_dir artifacts/fluxplanner --target_loss 0.95 --min_steps 200 --patience 200"
```

## 5) Train Renderer with Plan Latents

```powershell
.\scripts\run_renderer_with_latent.ps1 -Dataset data/processed/plan_only.jsonl -PlannerDir artifacts/fluxplanner -OutputDir artifacts/renderer_with_latent -Lr 5e-5 -MaxGradNorm 1.0
```

If you hit CUDA OOM, use smaller settings:

```powershell
wsl -d Ubuntu -- bash -lc "cd /mnt/s/Code\ Projects/D-CALM && PYTORCH_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/train_renderer_with_latent.py --dataset data/processed/plan_only.jsonl --planner_dir artifacts/fluxplanner --output_dir artifacts/renderer_with_latent --max_seq_length 512 --prefix_len 8 --epochs 1 --grad_accum 16 --log_steps 5 --lr 5e-5 --max_grad_norm 1.0"
```

## 6) End-to-End Inference (FluxPlanner -> Renderer)

```powershell
wsl -d Ubuntu -- bash -lc "cd /mnt/s/Code\ Projects/D-CALM && .venv/bin/python scripts/infer_with_flux.py --prompt 'Write a concise project plan for a small web app.' --planner_dir artifacts/fluxplanner --renderer_dir artifacts/renderer_with_latent --base_model Qwen/Qwen2.5-7B-Instruct"
```

## 7) Package for Ollama and Run (Windows)

```powershell
.\scripts\run_ollama_package.ps1 -ModelName d-calm -GgufPath artifacts\gguf\model.q4_0.gguf
.\scripts\run_ollama_run.ps1 -ModelName d-calm
```
