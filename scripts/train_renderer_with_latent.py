import argparse
import json
import math
import os

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig

from train_fluxplanner import FluxConfig, TextEncoder


class PrefixProjector(nn.Module):
    def __init__(self, latent_len, latent_dim, hidden, prefix_len):
        super().__init__()
        self.prefix_len = prefix_len
        self.proj = nn.Linear(latent_len * latent_dim, prefix_len * hidden)

    def forward(self, z):
        x = self.proj(z.view(z.size(0), -1))
        return x.view(z.size(0), self.prefix_len, -1)


def load_plan_encoder(cfg, weights_path, device):
    enc = TextEncoder(
        vocab_size=None,
        max_len=cfg.max_plan_len,
        hidden=cfg.enc_hidden,
        layers=cfg.enc_layers,
        heads=cfg.enc_heads,
    )
    return enc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--planner_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_id", default=FluxConfig.model_id)
    parser.add_argument("--prefix_len", type=int, default=16)
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--nan_patience", type=int, default=20)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.path.join(args.planner_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = FluxConfig(**json.load(f))

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)

    # Load plan encoder + projection
    vocab_size = len(tokenizer)
    plan_encoder = TextEncoder(
        vocab_size,
        cfg.max_plan_len,
        cfg.enc_hidden,
        cfg.enc_layers,
        cfg.enc_heads,
    ).to(device)
    plan_encoder.load_state_dict(torch.load(os.path.join(args.planner_dir, "plan_encoder.pt"), map_location=device))
    plan_encoder.eval()

    plan_to_latent = nn.Linear(cfg.enc_hidden, cfg.latent_len * cfg.latent_dim).to(device)
    plan_to_latent.load_state_dict(torch.load(os.path.join(args.planner_dir, "plan_to_latent.pt"), map_location=device))
    plan_to_latent.eval()

    prefix_proj = PrefixProjector(cfg.latent_len, cfg.latent_dim, model.config.hidden_size, args.prefix_len).to(device)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        model_dtype = torch.bfloat16
    else:
        model_dtype = next(model.parameters()).dtype
    prefix_proj = prefix_proj.to(model_dtype)

    opt = torch.optim.AdamW(
        list(prefix_proj.parameters()) + list(model.parameters()),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-5,
    )

    def tokenize_text(text):
        return tokenizer(
            text,
            max_length=args.max_seq_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

    def format_example(row):
        prompt = row["prompt"].strip()
        plan = json.dumps(row["plan"], ensure_ascii=True)
        response = row["response"].strip()
        user = (
            "User prompt:\n"
            f"{prompt}\n\n"
            "Answer the user."
        )
        text = f"System: You are a helpful assistant.\nUser: {user}\nAssistant: {response}"
        plan_tokens = tokenizer(
            plan,
            max_length=cfg.max_plan_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return text, plan_tokens

    # Load dataset
    rows = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    step = 0
    consecutive_nan = 0
    model.train()
    for epoch in range(args.epochs):
        for row in rows:
            text, plan_tokens = format_example(row)
            enc = tokenize_text(text)
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            labels = input_ids.clone()

            plan_ids = plan_tokens["input_ids"].to(device)
            plan_mask = plan_tokens["attention_mask"].to(device)
            with torch.no_grad():
                plan_vec = plan_encoder(plan_ids, plan_mask)
                z0 = plan_to_latent(plan_vec).view(-1, cfg.latent_len, cfg.latent_dim)

            z0 = z0.to(model_dtype)
            prefix = prefix_proj(z0)
            inputs_embeds = model.get_input_embeddings()(input_ids).to(model_dtype)
            inputs_embeds = torch.cat([prefix, inputs_embeds], dim=1)

            prefix_mask = torch.ones((attn.size(0), prefix.size(1)), device=device)
            attn = torch.cat([prefix_mask, attn], dim=1)
            labels = torch.cat([
                torch.full((labels.size(0), prefix.size(1)), -100, device=device),
                labels,
            ], dim=1)

            with torch.autocast(device_type="cuda", dtype=model_dtype, enabled=torch.cuda.is_available()):
                outputs = model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn,
                    labels=labels,
                )
            loss = outputs.loss
            if torch.isnan(loss) or torch.isinf(loss):
                consecutive_nan += 1
                print(f"step={step} loss=nan_or_inf - skipping update")
                opt.zero_grad()
                step += 1
                if args.nan_patience and consecutive_nan >= args.nan_patience:
                    print(f"Too many NaNs ({consecutive_nan}). Stopping.")
                    return
                continue
            consecutive_nan = 0
            loss = loss / args.grad_accum
            loss.backward()

            if (step + 1) % args.grad_accum == 0:
                if args.max_grad_norm and args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(prefix_proj.parameters()) + list(model.parameters()),
                        args.max_grad_norm,
                    )
                opt.step()
                opt.zero_grad()

            if step % args.log_steps == 0:
                print(f"step={step} loss={loss.item():.4f}")
            step += 1

    model.save_pretrained(args.output_dir)
    prefix_state = {
        "prefix_proj": prefix_proj.state_dict(),
        "config": {
            "prefix_len": args.prefix_len,
            "latent_len": cfg.latent_len,
            "latent_dim": cfg.latent_dim,
        },
    }
    torch.save(prefix_state, os.path.join(args.output_dir, "prefix_proj.pt"))
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
