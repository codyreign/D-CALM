import argparse
import json
import os

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from train_fluxplanner import FluxConfig, TextEncoder, FluxPlanner


class PrefixProjector(nn.Module):
    def __init__(self, latent_len, latent_dim, hidden, prefix_len):
        super().__init__()
        self.prefix_len = prefix_len
        self.proj = nn.Linear(latent_len * latent_dim, prefix_len * hidden)

    def forward(self, z):
        x = self.proj(z.view(z.size(0), -1))
        return x.view(z.size(0), self.prefix_len, -1)


def load_fluxplanner(planner_dir, device):
    with open(os.path.join(planner_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = FluxConfig(**json.load(f))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)

    vocab_size = len(tokenizer)
    plan_encoder = TextEncoder(
        vocab_size,
        cfg.max_plan_len,
        cfg.enc_hidden,
        cfg.enc_layers,
        cfg.enc_heads,
    ).to(device)
    prompt_encoder = TextEncoder(
        vocab_size,
        cfg.max_prompt_len,
        cfg.enc_hidden,
        cfg.enc_layers,
        cfg.enc_heads,
    ).to(device)
    plan_to_latent = nn.Linear(cfg.enc_hidden, cfg.latent_len * cfg.latent_dim).to(device)
    planner = FluxPlanner(
        cfg.latent_len,
        cfg.latent_dim,
        cfg.enc_hidden,
        cfg.denoise_layers,
        cfg.denoise_heads,
    ).to(device)

    plan_encoder.load_state_dict(torch.load(os.path.join(planner_dir, "plan_encoder.pt"), map_location=device))
    prompt_encoder.load_state_dict(torch.load(os.path.join(planner_dir, "prompt_encoder.pt"), map_location=device))
    plan_to_latent.load_state_dict(torch.load(os.path.join(planner_dir, "plan_to_latent.pt"), map_location=device))
    planner.load_state_dict(torch.load(os.path.join(planner_dir, "fluxplanner.pt"), map_location=device))

    plan_encoder.eval()
    prompt_encoder.eval()
    planner.eval()
    plan_to_latent.eval()

    return cfg, tokenizer, prompt_encoder, planner


def sample_latent(cfg, tokenizer, prompt_encoder, planner, prompt, device, steps=6):
    tok = tokenizer(
        prompt,
        max_length=cfg.max_prompt_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    prompt_ids = tok["input_ids"].to(device)
    prompt_mask = tok["attention_mask"].to(device)

    with torch.no_grad():
        cond_vec = prompt_encoder(prompt_ids, prompt_mask)

    z = torch.randn(1, cfg.latent_len, cfg.latent_dim, device=device)
    timesteps = torch.linspace(cfg.timesteps - 1, 0, steps, device=device).long()
    for t in timesteps:
        t_batch = torch.full((1,), t, device=device, dtype=torch.long)
        with torch.no_grad():
            pred = planner(z, t_batch, cond_vec)
        # One-step update (DDPM-style)
        z = pred
    return z


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--planner_dir", default="artifacts/fluxplanner")
    parser.add_argument("--renderer_dir", default="artifacts/renderer_with_latent")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--prefix_len", type=int, default=16)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg, planner_tok, prompt_encoder, planner = load_fluxplanner(args.planner_dir, device)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    )
    renderer = PeftModel.from_pretrained(base, args.renderer_dir)
    renderer.eval()

    z = sample_latent(cfg, planner_tok, prompt_encoder, planner, args.prompt, device, steps=args.steps)

    prefix_proj_state = torch.load(os.path.join(args.renderer_dir, "prefix_proj.pt"), map_location=device)
    prefix_proj = PrefixProjector(
        prefix_proj_state["config"]["latent_len"],
        prefix_proj_state["config"]["latent_dim"],
        renderer.config.hidden_size,
        prefix_proj_state["config"]["prefix_len"],
    ).to(device)
    prefix_proj.load_state_dict(prefix_proj_state["prefix_proj"])
    prefix_proj.eval()

    model_dtype = next(renderer.parameters()).dtype
    prefix_proj = prefix_proj.to(model_dtype)
    z = z.to(model_dtype)
    prefix = prefix_proj(z)

    user = f"User prompt:\n{args.prompt}\n\nAnswer the user."
    text = f"System: You are a helpful assistant.\nUser: {user}\nAssistant:"

    enc = tokenizer(text, return_tensors="pt")
    embed_device = renderer.get_input_embeddings().weight.device
    input_ids = enc["input_ids"].to(embed_device)
    attn = enc["attention_mask"].to(embed_device)

    inputs_embeds = renderer.get_input_embeddings()(input_ids).to(model_dtype)
    prefix = prefix.to(inputs_embeds.device)
    inputs_embeds = torch.cat([prefix, inputs_embeds], dim=1)
    prefix_mask = torch.ones((attn.size(0), prefix.size(1)), device=device)
    prefix_mask = prefix_mask.to(embed_device)
    attn = torch.cat([prefix_mask, attn], dim=1)

    outputs = renderer.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attn,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    # Drop the prefix tokens when decoding.
    gen_ids = outputs[:, prefix.size(1):]
    print(tokenizer.decode(gen_ids[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
