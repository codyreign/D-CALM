import argparse
import json
from datasets import load_dataset

DEFAULT_DATASETS = [
    "Open-Orca/OpenOrca",
    "HuggingFaceH4/ultrachat_200k",
]

PROMPT_FIELDS = ["prompt", "instruction", "question", "input"]
RESPONSE_FIELDS = ["response", "output", "answer", "completion"]


def detect_fields(columns):
    prompt = next((c for c in PROMPT_FIELDS if c in columns), None)
    response = next((c for c in RESPONSE_FIELDS if c in columns), None)
    return prompt, response


def row_to_pair(row, source):
    columns = set(row.keys())
    if "messages" in columns and isinstance(row["messages"], list):
        msgs = [m for m in row["messages"] if isinstance(m, dict)]
        user = next((m.get("content") for m in msgs if m.get("role") == "user"), None)
        assistant = next((m.get("content") for m in msgs if m.get("role") == "assistant"), None)
        if user and assistant:
            return {"prompt": user, "response": assistant, "source": source}
    prompt_field, response_field = detect_fields(columns)
    if prompt_field and response_field:
        prompt = row.get(prompt_field)
        response = row.get(response_field)
        if isinstance(prompt, str) and isinstance(response, str):
            return {"prompt": prompt, "response": response, "source": source}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    out_path = args.out
    total = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for ds in args.datasets:
            split = "train"
            if ds == "HuggingFaceH4/ultrachat_200k":
                split = "train_sft"
            data = load_dataset(ds, split=split)
            for row in data:
                item = row_to_pair(row, ds)
                if not item:
                    continue
                f.write(json.dumps(item, ensure_ascii=True) + "\n")
                total += 1
                if args.max_samples and total >= args.max_samples:
                    print(f"Reached max_samples={args.max_samples}")
                    return

    print(f"Wrote {total} rows to {out_path}")


if __name__ == "__main__":
    main()
