"""Offline smoke check for the D-CALM data pipeline; standard library only."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(script, *args):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    scripts = sorted(SCRIPTS.glob("*.py"))
    for path in scripts:
        compile(path.read_bytes(), str(path), "exec")

    with tempfile.TemporaryDirectory(prefix="dcalm-smoke-") as scratch:
        scratch = Path(scratch)
        inputs = [scratch / "a.jsonl", scratch / "b.jsonl"]
        for source, path in enumerate(inputs):
            rows = [
                {"prompt": f"example-{source}-{i}", "plan": {"steps": ["test"]}, "response": "ok"}
                for i in range(12)
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        mixed = scratch / "mixed.jsonl"
        mix_args = ("--inputs", *inputs, "--out", mixed, "--max_samples", 12, "--weights", 1, 2, "--seed", 42)
        run("mix_datasets.py", *mix_args)
        snapshot = mixed.read_bytes()
        run("mix_datasets.py", *mix_args)
        rows = read_rows(mixed)
        counts = [sum(row["prompt"].startswith(f"example-{source}-") for row in rows) for source in range(2)]
        if mixed.read_bytes() != snapshot or len(rows) != 12 or counts != [4, 8]:
            raise RuntimeError(f"Expected repeatable 1:2 sample, got {counts}")

        train, evaluate = scratch / "train.jsonl", scratch / "eval.jsonl"
        split_args = ("--in", mixed, "--train_out", train, "--eval_out", evaluate, "--eval_ratio", 0.5, "--seed", 42)
        run("split_dataset.py", *split_args)
        snapshot = (train.read_bytes(), evaluate.read_bytes())
        run("split_dataset.py", *split_args)
        train_ids = {row["prompt"] for row in read_rows(train)}
        eval_ids = {row["prompt"] for row in read_rows(evaluate)}
        if (
            (train.read_bytes(), evaluate.read_bytes()) != snapshot
            or not train_ids
            or not eval_ids
            or train_ids & eval_ids
            or train_ids | eval_ids != {row["prompt"] for row in rows}
        ):
            raise RuntimeError("Expected a repeatable, nonempty, disjoint split covering the mixed fixture")

    print(f"PASS: {len(scripts)} Python scripts compiled; 12 synthetic records mixed (4/8), split repeatably ({len(train_ids)}/{len(eval_ids)}).")
    print("No dependency installation, model load, training, network requests, or quality benchmark.")


if __name__ == "__main__":
    main()
