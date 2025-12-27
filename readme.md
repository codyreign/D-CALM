# ThreadFlux  
### D-CALM Architecture  
**Diffusion-driven Continuous Adaptive Learning Model**

ThreadFlux is an experimental learning architecture designed for **fast, continual learning on limited hardware** (e.g. a single RTX 4090 laptop GPU).

It prioritizes:
- architectural efficiency
- online / continual learning
- modular adaptation

over brute-force pretraining of massive static models.

---

## Reality Check: Training Large Models on a Single RTX 4090

A laptop RTX 4090 provides approximately **16 GB VRAM** (~16376 MiB).

This is excellent for experimentation — but **full from-scratch training of large transformers is not feasible**.

Training a 20B parameter transformer requires storing:
- model weights
- gradients
- optimizer states

This alone exceeds available VRAM by a wide margin.

> **Conclusion:**  
> ThreadFlux is **not** designed to fully pretrain a 20B model on one GPU.  
> It is designed to **learn efficiently with far fewer actively trainable parameters**.

---

## Training Time Estimates (Compute-Only)

Approximation used:

```text
Training FLOPs ≈ 6 × N × D
(N = parameters, D = tokens)
Assumptions
1B training tokens

Sustained throughput of 50 / 100 / 150 TFLOPs
(real efficiency varies with kernels, batch size, IO, datatype, etc.)

Estimated Times
Params	Fits 16 GB for full training?	50 TFLOPs	100 TFLOPs	150 TFLOPs
0.3B	yes (tight)	0.42 days	0.21 days	0.14 days
0.7B	maybe (tight / tricks)	0.97 days	0.49 days	0.32 days
1B	maybe (tight / tricks)	1.39 days	0.69 days	0.46 days
3B	no	4.17 days	2.08 days	1.39 days
7B	no	9.72 days	4.86 days	3.24 days
13B	no	18.06 days	9.03 days	6.02 days
20B	no	27.78 days	13.89 days	9.26 days

Even when compute time looks plausible, VRAM makes >~0.7–1B full training impractical on a single laptop GPU.

“One Day of Training — How Many Parameters?”
Using a reasonable tokens-to-parameters ratio (≈20:1):

~0.2–0.4B parameters can be trained properly in ~1 day on a single 4090.

Larger models can be trained, but will be under-trained and stall early.

Fine-tuning, distillation, or adapter training can still yield strong behavior quickly —
but that is not equivalent to foundation pretraining.

What ThreadFlux Is (and Is Not)
ThreadFlux is
an architecture, not just a model

designed for continual / online learning

optimized for fast adaptation with small parameter updates

modular, checkpointable, and restart-safe

ThreadFlux is not
a claim of consciousness

a magic replacement for large-scale pretraining

a full diffusion language model

Architecture Overview
ThreadFlux combines:

a stable core

a tiny diffusion-based planner

plastic, gated learning modules that update live

Components
A. Core (Mostly Frozen)
Size: ~0.7B–1.3B parameters (or alternative fast backbone)

Responsibilities:

grammar

tokenization

general knowledge representation

base reasoning loop

Training:

slow

careful

rarely updated

The Core provides stability.

B. FluxPlanner (Latent Diffusion / Score Model)
Input:

conversation state

retrieved memories

Output:

Plan Latent (≈8–32 intent vectors)

Sampling:

4–8 denoise steps (not 50–100)

Purpose:

shape global structure (goals, constraints, tone)

operate in a small continuous latent space

avoid diffusion over full token sequences

C. Renderer (Autoregressive Decoder)
Conditions on:

user prompt

retrieved memory

Plan Latent

Outputs:

final response tokens

D. SynapseBank (Always-Learning Modules)
Contains many small, cheap modules:

LoRA / IA3-style adapters

fast weights (session-local associative memory)

sparse micro-experts (tiny MLP shards)

Only a small subset is active per turn.

Learning happens here, not by rewriting the whole model.

E. MDL Gate (Information-Theoretic Controller)
Decides whether to:

update an existing synapse

create a new one

refuse to learn

Decision rule:

learning must reduce total description length

parameter cost is explicitly penalized

Implements Minimum Description Length (MDL):

learning = compression with a complexity cost

Continual Learning Loop (Per Turn)
Retrieve

pull relevant memories (vector search + recency + importance)

Plan

FluxPlanner denoises a plan latent (4–8 steps)

Render

generate tokens autoregressively

Micro-Learn

5–50 gradient steps

only on gated adapters / fast weights

Store

add experience to replay buffer

Preventing Catastrophic Forgetting
ThreadFlux combines:

curated replay buffers

stability penalties (EWC-style / Laplace-like)

optional “sleep” consolidation

Periodic consolidation:

distill SynapseBank → longer-lived adapters

rarely update Core

Stop / Test / Resume Training
Checkpoint includes:

Core weights

FluxPlanner weights

SynapseBank weights

optimizer states

replay buffer + memory index

Because plastic components are modular and small, you can:

pause after hours

test behavior

resume safely

Known Issues & Mitigations
Online Learning Poisoning
Fix: MDL Gate + anomaly filters

reject contradictions or identity-rewriting inputs

require compression gain before committing learning

Unbounded Module Growth
Fix: parameter budget + eviction

modules pay “rent”

unused or low-value modules are merged or deleted

Diffusion Planner Overhead
Fix: keep it tiny

small latent

few steps

optional bypass for trivial prompts

Continual Forgetting
Fix: replay + stability penalties

curated replay anchors

importance-weighted protection

Practical Training Plan (Single RTX 4090)
Phase 0: Bootstrap with a Teacher
Generate triples:

text
Copy code
(prompt, plan_sketch, response)
Plan sketches include:

goal

constraints

steps

tone

tool usage

refusal / safety flags

Phase 1: Train Planner + Adapters
freeze most of Core

train FluxPlanner

train SynapseBank adapters

Phase 2: Teach It to Learn
Meta-learning-lite:

many tiny tasks

train gating policy for fast adaptation

reward: rapid loss drop + low forgetting

No full MAML — too expensive.

Why ThreadFlux Reduces Training Time
Learning is no longer “rewrite billions of weights.”

Instead:

stable core

tiny diffusion planner for structure

small plastic modules for adaptation

These are:

cheap to train

easy to checkpoint

safe to revert

continuously learnable

Status
ThreadFlux is experimental and under active development.

Expect iteration, refactors, and sharp edges.

Contributions, critiques, and replication attempts are welcome.