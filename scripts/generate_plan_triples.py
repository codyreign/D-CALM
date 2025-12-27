import argparse
import json
import time
import urllib.request
import urllib.error

DEFAULT_MODEL = "gpt-oss:20b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"

PLAN_SYSTEM = (
    "You are a planner. Return ONLY a single-line JSON object with keys: "
    "goal (string), constraints (array of strings), steps (array of strings), "
    "tone (string), tools (array of strings), safety (array of strings). "
    "No markdown, no code fences, no extra text."
)

RESPONSE_SYSTEM = (
    "You are a helpful assistant. Use the provided plan to produce a clear, "
    "complete response. Do not mention the plan explicitly."
)


def call_ollama(host, model, prompt, system, temperature=0.2, top_p=0.9, timeout=300):
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
        },
    }
    data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama request failed: {exc}")
    result = json.loads(body)
    return result.get("response", "")


def parse_plan(text):
    text = text.strip()
    if not text:
        return None
    # Try direct JSON parse.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try to salvage JSON substring.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


def read_prompts(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt = obj.get("prompt") or obj.get("instruction")
            if isinstance(prompt, str) and prompt.strip():
                yield prompt.strip(), obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--out", dest="out_path", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama_host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()

    start = time.time()
    processed = 0
    failures = 0
    count = 0
    with open(args.out_path, "w", encoding="utf-8") as out_f:
        for prompt, meta in read_prompts(args.in_path):
            processed += 1
            plan_prompt = f"User prompt: {prompt}"
            plan_text = call_ollama(
                args.ollama_host,
                args.model,
                plan_prompt,
                PLAN_SYSTEM,
                timeout=args.timeout,
            )
            plan = parse_plan(plan_text)
            if not isinstance(plan, dict):
                failures += 1
                if args.log_every and processed % args.log_every == 0:
                    elapsed = time.time() - start
                    rate = processed / elapsed if elapsed else 0.0
                    print(
                        f"processed={processed} ok={count} failed={failures} rate={rate:.2f}/s",
                        flush=True,
                    )
                continue

            response_prompt = (
                "User prompt:\n"
                f"{prompt}\n\n"
                "Plan (JSON):\n"
                f"{json.dumps(plan, ensure_ascii=True)}\n\n"
                "Answer the user."
            )
            response_text = call_ollama(
                args.ollama_host,
                args.model,
                response_prompt,
                RESPONSE_SYSTEM,
                timeout=args.timeout,
            )
            response_text = response_text.strip()
            if not response_text:
                failures += 1
                if args.log_every and processed % args.log_every == 0:
                    elapsed = time.time() - start
                    rate = processed / elapsed if elapsed else 0.0
                    print(
                        f"processed={processed} ok={count} failed={failures} rate={rate:.2f}/s",
                        flush=True,
                    )
                continue

            item = {
                "prompt": prompt,
                "plan": plan,
                "response": response_text,
                "source": "ollama:gpt-oss:20b",
                "source_meta": meta.get("source"),
            }
            out_f.write(json.dumps(item, ensure_ascii=True) + "\n")
            count += 1
            if args.log_every and processed % args.log_every == 0:
                elapsed = time.time() - start
                rate = processed / elapsed if elapsed else 0.0
                print(
                    f"processed={processed} ok={count} failed={failures} rate={rate:.2f}/s",
                    flush=True,
                )
            if args.sleep:
                time.sleep(args.sleep)
            if args.max_samples and count >= args.max_samples:
                break

    print(f"Wrote {count} samples to {args.out_path}")


if __name__ == "__main__":
    main()
