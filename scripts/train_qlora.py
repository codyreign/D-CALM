import argparse
import json
import inspect
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig
from transformers import BitsAndBytesConfig
import torch

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the provided plan to produce a clear, "
    "complete response. Do not mention the plan explicitly."
)


def format_example(example, tokenizer):
    prompt = example["prompt"].strip()
    plan = json.dumps(example["plan"], ensure_ascii=True)
    response = example["response"].strip()

    user = (
        "User prompt:\n"
        f"{prompt}\n\n"
        "Plan (JSON):\n"
        f"{plan}\n\n"
        "Answer the user."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": response},
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    else:
        text = f"System: {SYSTEM_PROMPT}\nUser: {user}\nAssistant: {response}"
    return {"text": text}

def supports_param(callable_obj, name):
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False
    return name in params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--eval_dataset", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=200)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)

    data = load_dataset("json", data_files=args.dataset, split="train")
    data = data.map(lambda ex: format_example(ex, tokenizer), remove_columns=data.column_names)
    eval_data = None
    if args.eval_dataset:
        eval_data = load_dataset("json", data_files=args.eval_dataset, split="train")
        eval_data = eval_data.map(lambda ex: format_example(ex, tokenizer), remove_columns=eval_data.column_names)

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

    training_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        bf16=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        logging_strategy="steps",
        save_strategy="steps",
        report_to="none",
        gradient_checkpointing=True,
    )
    if eval_data is not None:
        # Transformers changed this arg name across versions; handle both.
        if supports_param(TrainingArguments.__init__, "evaluation_strategy"):
            training_kwargs["evaluation_strategy"] = "steps"
        elif supports_param(TrainingArguments.__init__, "eval_strategy"):
            training_kwargs["eval_strategy"] = "steps"
        training_kwargs["eval_steps"] = args.eval_steps

    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=data,
        eval_dataset=eval_data,
        peft_config=lora_config,
    )
    # Older TRL versions may not accept max_seq_length.
    if supports_param(SFTTrainer.__init__, "tokenizer"):
        trainer_kwargs["tokenizer"] = tokenizer
    elif supports_param(SFTTrainer.__init__, "processing_class"):
        trainer_kwargs["processing_class"] = tokenizer
    if supports_param(SFTTrainer.__init__, "dataset_text_field"):
        trainer_kwargs["dataset_text_field"] = "text"
    if supports_param(SFTTrainer.__init__, "max_seq_length"):
        trainer_kwargs["max_seq_length"] = args.max_seq_length

    trainer = SFTTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
