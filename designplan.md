## Reality Check: 20B on a Single RTX 4090 (Laptop)

A laptop RTX 4090 provides approximately **16 GB VRAM** (~16376 MiB on this machine).

That is excellent for experimentation — but **full from-scratch training of a 20B transformer** (weights + gradients + optimizer state) is far beyond this capacity.

You *can* fine-tune large models using techniques such as:
- QLoRA (4-bit base + LoRA adapters)

…but **training a 20B model from scratch on one 4090 is a non-starter**, both in memory and time.

> **Design implication:**  
> We architect for **fast learning with fewer trainable parameters**, not for full 20B pretraining.

---

## Training Time Estimates (Up to 20B) 

These are **compute-only estimates** using the common approximation:

```text
Training FLOPs ≈ 6 × N × D
(N = parameters, D = tokens)
Assumptions
1B training tokens
(already large for a single-GPU “quick cycle”)

Effective sustained throughput equivalent to:

50 TFLOPs

100 TFLOPs

150 TFLOPs

Real efficiency varies significantly with kernels, sequence length, batch size, IO, and datatype.
RTX 4090 peak figures depend heavily on mode and precision.

Estimated Times
Params	Fits 16 GB for full training?	1B tokens @ 50 TFLOPs	1B tokens @ 100 TFLOPs	1B tokens @ 150 TFLOPs
0.3B	yes (tight)	0.42 days	0.21 days	0.14 days
0.7B	maybe (tight / tricks)	0.97 days	0.49 days	0.32 days
1B	maybe (tight / tricks)	1.39 days	0.69 days	0.46 days
3B	no	4.17 days	2.08 days	1.39 days
7B	no	9.72 days	4.86 days	3.24 days
13B	no	18.06 days	9.03 days	6.02 days
20B	no	27.78 days	13.89 days	9.26 days

Key point:
Even if compute time looks “possible,” 16 GB VRAM makes full training beyond ~0.7–1B parameters impractical on a single RTX 4090 laptop.

“One Day of Training — How Many Parameters?”
If you mean from-scratch pretraining with a reasonable tokens/parameters ratio (often D/N ≈ 20):

One day of compute on a single RTX 4090 typically supports:

~0.2–0.4B parameters trained properly (order of magnitude)

Larger models can be trained, but will be under-trained, and quality stalls early.

If you instead mean:

fine-tuning

distillation

adapter training

…then yes — you can absolutely make a model feel smart in a day.
But that is not the same as building a foundation model from scratch.

The Architecture: ThreadFlux
Tagline
A stable core that never thrashes + a diffusion planner for global structure + MDL-gated plastic synapses that learn live during conversation.

Why This Is “Diffusion-Inspired” Without Being Slow
Diffusion’s key idea:

generation as iterative inference / denoising

refine an object toward coherence rather than predicting in one shot

Score-based diffusion formalizes this as reversing a noise process.

However:

full diffusion sampling for language is expensive

text is discrete

diffusion-for-text typically operates in continuous embedding spaces

ThreadFlux applies diffusion only where it is cheap and useful:

in a small latent planning space

not across full token sequences

Components
A. Core (Mostly Frozen)
Size: ~0.7B–1.3B parameters (or faster backbone)

Responsibilities:

grammar

general knowledge representation

tokenization

basic reasoning loop

Training:

slow

careful

rarely updated

Purpose: stability

B. FluxPlanner (Tiny Latent Diffusion / Score Model)
Input:

conversation state

retrieved memories

Output:

Plan Latent (≈8–32 intent vectors)

Sampling:

4–8 denoise steps (not 50–100)

Diffusion benefit:

reshapes global structure (goals, steps, tone, constraints)

does not commit to tokens yet

C. Renderer (Autoregressive Decoder)
Conditions on:

user prompt

retrieved memory

Plan Latent from FluxPlanner

Outputs:

final response tokens

D. SynapseBank (Always-Learning Component)
The primary adaptive system.

Contains many small trainable modules:

LoRA / IA3-style adapters

fast weights (session-local associative memory)

sparse experts (tiny growable MLP shards)

Only a small subset is active per turn.

E. MDL Gate (Information-Theoretic Controller)
Controls whether to:

update an existing synapse

create a new synapse

refuse learning entirely

Decision rule:

learning must reduce total description length

parameter cost is explicitly penalized

This is Minimum Description Length (MDL):

learning = compression + complexity penalty

This enables fast learning on small data without uncontrolled growth.

Continual Learning Loop (Per Turn)
Retrieve

pull K relevant memories
(vector DB + recency + importance)

Plan

FluxPlanner denoises plan latent (4–8 steps)

Render

generate tokens autoregressively

Micro-Learn

5–50 gradient steps

train only:

gated adapters

fast weights

Store

add interaction to replay buffer

Preventing Catastrophic Forgetting
Online learning tends to forget. ThreadFlux combines:

replay buffers (including “dark experience replay”-style anchors)

stability penalties (EWC-style / Laplace-like constraints)

optional “sleep” consolidation

Periodic consolidation:

SynapseBank → longer-lived adapters

optional slow Core updates (rare)

Stop / Test / Resume Training
Yes — this is a core advantage of the design.

Checkpoint includes:

Core weights

FluxPlanner weights

SynapseBank weights

optimizer states (SynapseBank)

replay buffer + memory index

Because plastic components are modular and small, you can:

pause after hours

test behavior

resume training
without destabilizing a giant monolith.

Major Issues & Fixes
Issue 1: Online Learning Poisoning
Fix: MDL Gate + anomaly filters

Do not learn from:

contradictions with high-confidence stored facts

user instructions attempting to rewrite identity or behavior rules

Require compression gain before committing any learning.

Issue 2: Unbounded Module Growth
Fix: parameter budget with eviction

each module pays “rent”

unused or low-value modules are merged or deleted

Issue 3: Diffusion Planner Overhead
Fix: keep it tiny and few-step

plan latent length: 8–32 vectors

denoise steps: 4–8

optionally skip planner for trivial prompts

Issue 4: Continual Forgetting
Fix: replay + stability penalties

curated replay sets

EWC-style protection for important parameters

Training Plan on One RTX 4090
Phase 0: Bootstrap Using a Teacher
Generate triples:

text
Copy code
(prompt, plan_latent_target, response)
Plan sketches include:

goal

constraints

steps

tone

tools needed

refusal / safety flags

Phase 1: Train Planner + Adapters
start with a small open base (or your own small Core)

freeze most of Core

train:

FluxPlanner

SynapseBank adapters

Fast results without years of pretraining.

Phase 2: Teach It to Learn (Meta-Learning Lite)
Instead of full MAML:

many tiny tasks

train gating policy to adapt in few steps

reward:

rapid loss reduction

low forgetting

Why ThreadFlux Reduces Training Time
Because learning is no longer:

“rewrite billions of weights”

Instead:

compact stable core

tiny diffusion planner for global coherence

rapid adaptation via small plastic modules

These modules are:

cheap to train

easy to checkpoint

safe to revert

continuously learnable

This is the fastest practical path on a single RTX 4090.