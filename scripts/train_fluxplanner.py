import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import List

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer


@dataclass
class FluxConfig:
    model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    latent_len: int = 8
    latent_dim: int = 256
    enc_layers: int = 2
    enc_hidden: int = 512
    enc_heads: int = 8
    denoise_layers: int = 4
    denoise_heads: int = 8
    max_prompt_len: int = 256
    max_plan_len: int = 512
    timesteps: int = 1000


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, max_len, hidden, layers, heads):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, hidden)
        self.pos_emb = nn.Embedding(max_len, hidden)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.max_len = max_len

    def forward(self, input_ids, attention_mask):
        bsz, seq = input_ids.shape
        pos = torch.arange(seq, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        key_padding = attention_mask == 0
        x = self.encoder(x, src_key_padding_mask=key_padding)
        # mean pool over non-pad
        mask = attention_mask.unsqueeze(-1)
        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return x


class FluxPlanner(nn.Module):
    def __init__(self, latent_len, latent_dim, cond_dim, layers, heads):
        super().__init__()
        self.latent_len = latent_len
        self.latent_dim = latent_dim
        self.time_emb = nn.Sequential(
            nn.Linear(1, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.cond_proj = nn.Linear(cond_dim, latent_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=heads,
            dim_feedforward=latent_dim * 4,
            batch_first=True,
        )
        self.denoiser = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.out = nn.Linear(latent_dim, latent_dim)

    def forward(self, z_t, t, cond_vec):
        # z_t: [B, L, D], t: [B], cond_vec: [B, cond_dim]
        t = t.float().unsqueeze(-1) / 1000.0
        t_emb = self.time_emb(t).unsqueeze(1)
        cond = self.cond_proj(cond_vec).unsqueeze(1)
        x = z_t + t_emb + cond
        x = self.denoiser(x)
        return self.out(x)


class PlanDataset(Dataset):
    def __init__(self, path, tokenizer, cfg: FluxConfig):
        self.rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prompt = obj.get("prompt")
                plan = obj.get("plan")
                if not isinstance(prompt, str) or not isinstance(plan, dict):
                    continue
                self.rows.append((prompt, json.dumps(plan, ensure_ascii=True)))
        self.tokenizer = tokenizer
        self.cfg = cfg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        prompt, plan = self.rows[idx]
        p = self.tokenizer(
            prompt,
            max_length=self.cfg.max_prompt_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        pl = self.tokenizer(
            plan,
            max_length=self.cfg.max_plan_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "prompt_ids": p["input_ids"].squeeze(0),
            "prompt_mask": p["attention_mask"].squeeze(0),
            "plan_ids": pl["input_ids"].squeeze(0),
            "plan_mask": pl["attention_mask"].squeeze(0),
        }


def cosine_beta_schedule(timesteps):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.02)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model_id", default=FluxConfig.model_id)
    parser.add_argument("--latent_len", type=int, default=FluxConfig.latent_len)
    parser.add_argument("--latent_dim", type=int, default=FluxConfig.latent_dim)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_prompt_len", type=int, default=FluxConfig.max_prompt_len)
    parser.add_argument("--max_plan_len", type=int, default=FluxConfig.max_plan_len)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--target_loss", type=float, default=None)
    parser.add_argument("--min_steps", type=int, default=100)
    parser.add_argument("--patience", type=int, default=0)
    args = parser.parse_args()

    cfg = FluxConfig(
        model_id=args.model_id,
        latent_len=args.latent_len,
        latent_dim=args.latent_dim,
        max_prompt_len=args.max_prompt_len,
        max_plan_len=args.max_plan_len,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)

    dataset = PlanDataset(args.dataset, tokenizer, cfg)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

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

    params = list(plan_encoder.parameters()) + list(prompt_encoder.parameters())
    params += list(plan_to_latent.parameters()) + list(planner.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)

    betas = cosine_beta_schedule(cfg.timesteps).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    os.makedirs(args.out_dir, exist_ok=True)
    step = 0
    best_loss = None
    since_improve = 0
    for epoch in range(args.epochs):
        for batch in loader:
            plan_ids = batch["plan_ids"].to(device)
            plan_mask = batch["plan_mask"].to(device)
            prompt_ids = batch["prompt_ids"].to(device)
            prompt_mask = batch["prompt_mask"].to(device)

            plan_vec = plan_encoder(plan_ids, plan_mask)
            prompt_vec = prompt_encoder(prompt_ids, prompt_mask)
            z0 = plan_to_latent(plan_vec).view(-1, cfg.latent_len, cfg.latent_dim)

            t = torch.randint(0, cfg.timesteps, (z0.size(0),), device=device)
            noise = torch.randn_like(z0)
            alpha_t = alphas_cumprod[t].view(-1, 1, 1)
            z_t = torch.sqrt(alpha_t) * z0 + torch.sqrt(1 - alpha_t) * noise

            pred = planner(z_t, t, prompt_vec)
            loss = torch.mean((pred - noise) ** 2)

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 10 == 0:
                print(f"step={step} loss={loss.item():.4f}")
            if best_loss is None or loss.item() < best_loss:
                best_loss = loss.item()
                since_improve = 0
            else:
                since_improve += 1
            if args.save_every and step % args.save_every == 0:
                torch.save(plan_encoder.state_dict(), os.path.join(args.out_dir, "plan_encoder.pt"))
                torch.save(prompt_encoder.state_dict(), os.path.join(args.out_dir, "prompt_encoder.pt"))
                torch.save(plan_to_latent.state_dict(), os.path.join(args.out_dir, "plan_to_latent.pt"))
                torch.save(planner.state_dict(), os.path.join(args.out_dir, "fluxplanner.pt"))
                with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg.__dict__, f, indent=2)
            if args.target_loss is not None and step >= args.min_steps:
                if loss.item() <= args.target_loss:
                    print(f"Reached target_loss={args.target_loss} at step={step}. Stopping.")
                    epoch = args.epochs
                    break
            if args.patience and since_improve >= args.patience and step >= args.min_steps:
                print(f"No improvement for {args.patience} steps. Stopping at step={step}.")
                epoch = args.epochs
                break
            step += 1
        if args.target_loss is not None and step >= args.min_steps and best_loss is not None:
            if best_loss <= args.target_loss:
                break
        if args.patience and since_improve >= args.patience and step >= args.min_steps:
            break

    torch.save(plan_encoder.state_dict(), os.path.join(args.out_dir, "plan_encoder.pt"))
    torch.save(prompt_encoder.state_dict(), os.path.join(args.out_dir, "prompt_encoder.pt"))
    torch.save(plan_to_latent.state_dict(), os.path.join(args.out_dir, "plan_to_latent.pt"))
    torch.save(planner.state_dict(), os.path.join(args.out_dir, "fluxplanner.pt"))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.__dict__, f, indent=2)


if __name__ == "__main__":
    main()
