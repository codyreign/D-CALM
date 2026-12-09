# ThreadFlux / D-CALM

**Research prototype:** D-CALM (Diffusion-driven Continuous Adaptive Learning
Model) explores whether a small latent planner can improve how a language model
structures its answers. The prototype trains a planner and uses its latent
output as a prefix for an autoregressive renderer. It is not a general-purpose
assistant, pretrained model release, or demonstrated continual-learning system.

## What is here

| Area | Status |
| --- | --- |
| Data preparation | Python tools for mixing and splitting JSONL, and optional Ollama-based plan generation. |
| Latent planner | [Training script](scripts/train_fluxplanner.py) for a prompt-conditioned denoiser and plan encoder. |
| Renderer | [Training](scripts/train_renderer_with_latent.py) and [inference](scripts/infer_with_flux.py) scripts for a learned latent prefix plus adapters. |
| Continual learning | Memory retrieval, live adapter updates, MDL gating, and consolidation are design proposals, not capabilities demonstrated by this repository. |

```text
Prompt + plan samples -> train latent planner -> planner checkpoints
Prompt + plan + answer -> train renderer     -> adapter and prefix projector
Prompt -> planner -> latent prefix -> renderer -> generated answer
```

The renderer trains using latents encoded from reference plans. Inference uses
latents sampled by the planner. Training loss alone therefore does not show that
sampled plans improve the answers.

## Quick offline check

From the repository root, run with Python 3.9 or later:

```sh
python scripts/smoke_check.py
```

This compiles the tracked Python tools and exercises the mix and split commands
with seeded synthetic JSONL fixtures. It checks expected sample counts,
repeatability, and that train and evaluation IDs are disjoint and together
cover the input. It needs no PyTorch, model files, GPU, or network. It does not
validate training, inference, or model quality.

## Training and evaluation

[Training notes](training.md) document the experimental Windows/WSL workflow.
Several wrappers assume the original machine's paths and local model setup;
inspect them before use or invoke the individual Python scripts from your
checkout. Model weights, private datasets, and completed benchmark results are
not distributed here.

For the first useful comparison, hold out prompts **before** fitting either
condition, grouping near-duplicates together. Compare a renderer trained
without a planner to the latent-prefix pipeline under the same base-model
revision, source examples, evaluation prompts, and output token budget. Record
model and data revisions, hardware, settings, and seeds. Blind-score both
outputs for structure, constraint adherence, and factual accuracy; report
per-prompt scores, failures, end-to-end latency, and peak memory. Report
results for both conditions even if the planner loses. A separate
reference-plan latent control can help distinguish renderer limitations from
sampling failures. No such comparison is claimed here.

See the [historical design notes](designplan.md) for broader ideas and
illustrative compute estimates. Those estimates are hypotheses, not measured
speed or VRAM results.
