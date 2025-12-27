import argparse
import json
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--train_out", required=True)
    parser.add_argument("--eval_out", required=True)
    parser.add_argument("--eval_ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with open(args.train_out, "w", encoding="utf-8") as train_f, open(
        args.eval_out, "w", encoding="utf-8"
    ) as eval_f:
        for line in open(args.in_path, "r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError:
                continue
            if rng.random() < args.eval_ratio:
                eval_f.write(line + "\n")
            else:
                train_f.write(line + "\n")


if __name__ == "__main__":
    main()
