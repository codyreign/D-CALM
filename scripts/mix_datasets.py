import argparse
import json
import random
from typing import List


def reservoir_sample(path: str, k: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    sample = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if len(sample) < k:
                sample.append(obj)
            else:
                j = rng.randint(1, i)
                if j <= k:
                    sample[j - 1] = obj
    return sample


def parse_weights(weights: List[str], count: int) -> List[float]:
    if not weights:
        return [1.0] * count
    if len(weights) != count:
        raise ValueError("weights length must match number of inputs")
    return [float(w) for w in weights]


def compute_targets(max_samples: int, weights: List[float]) -> List[int]:
    total = sum(weights)
    targets = [int(max_samples * (w / total)) for w in weights]
    remainder = max_samples - sum(targets)
    for i in range(remainder):
        targets[i % len(targets)] += 1
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max_samples", type=int, required=True)
    parser.add_argument("--weights", nargs="*")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    weights = parse_weights(args.weights, len(args.inputs))
    targets = compute_targets(args.max_samples, weights)

    mixed = []
    for path, k in zip(args.inputs, targets):
        if k <= 0:
            continue
        mixed.extend(reservoir_sample(path, k, args.seed))

    rng = random.Random(args.seed)
    rng.shuffle(mixed)

    with open(args.out, "w", encoding="utf-8") as f:
        for item in mixed:
            f.write(json.dumps(item, ensure_ascii=True) + "\n")

    print(f"Wrote {len(mixed)} samples to {args.out}")


if __name__ == "__main__":
    main()
