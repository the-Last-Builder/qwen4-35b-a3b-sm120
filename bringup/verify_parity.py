#!/usr/bin/env python3
"""Capture deterministic greedy completions and compare exact server token IDs."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from build_agent_trace import MODEL, tokenizer

TASKS = (
    "List the first twenty prime numbers in ascending order.",
    "Describe how a binary search finds an item in a sorted array.",
    "Write a Python function that counts the words in a file.",
    "Translate into French: The red fox jumped over the river at dawn.",
    "What is a prefix cache? Explain in two sentences.",
    "Sort these keys alphabetically and explain the result: blue, white, amber, lime.",
    "Write a short report on why a database query might need an index.",
    "Explain the difference between a stack and a queue with examples.",
)


def prompts(tok):
    for i, task in enumerate(TASKS):
        n = 32 << i
        suffix = f"\nQuestion: {task}\nAnswer:"
        padding = tok.encode(" Previous tool call finished with status success." * 600)
        prompt = tok.decode(padding[: n - len(tok.encode(suffix))]) + suffix
        ids = tok.encode(prompt, add_special_tokens=False)
        if len(ids) != n:
            raise ValueError(f"Expected {n} prompt tokens; got {len(ids)}")
        yield {"prompt": prompt, "prompt_ids": ids}


def capture(url, model, item):
    body = {
        "model": model,
        "prompt": item["prompt"],
        "temperature": 0.0,
        "max_tokens": 64,
        "ignore_eos": True,
        "return_token_ids": True,
        "skip_special_tokens": False,
        "stream": False,
    }
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as response:
        data = json.load(response)
    choice = data["choices"][0]
    if choice["prompt_token_ids"] != item["prompt_ids"]:
        raise ValueError("Server prompt tokenization differs from Qwen4 tokenizer")
    if len(choice["token_ids"]) != 64 or data["usage"]["completion_tokens"] != 64:
        raise ValueError("Expected 64 generated tokens")
    return {"text": choice["text"], "token_ids": choice["token_ids"]}


def compare(a, b):
    pairs = list(zip(a["token_ids"], b["token_ids"], strict=True))
    return {
        "text_equal": a["text"] == b["text"],
        "tokens_equal": a["token_ids"] == b["token_ids"],
        "matching_positions": sum(left == right for left, right in pairs),
        "common_prefix_tokens": next((i for i, (x, y) in enumerate(pairs) if x != y), len(pairs)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=["vllm", "sglang"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--tokenizer", default=MODEL)
    parser.add_argument("--output", type=Path, default=Path("ref_greedy_fixture.json"))
    args = parser.parse_args()
    url = f"http://{args.host}:{args.port}/v1/completions"
    fixture = {
        "model": args.model,
        "temperature": 0.0,
        "max_tokens": 64,
        "ignore_eos": True,
        "prompts": list(prompts(tokenizer(args.tokenizer))),
    }
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved[key] != value for key, value in fixture.items()):
            raise ValueError("Existing fixture has different prompts or generation parameters")
        fixture = saved
    fixture[args.engine] = [capture(url, args.model, item) for item in fixture["prompts"]]
    if "vllm" in fixture and "sglang" in fixture:
        comparison = [
            compare(a, b) for a, b in zip(fixture["vllm"], fixture["sglang"], strict=True)
        ]
        fixture["comparison"] = comparison
        print(json.dumps(comparison, indent=2))
    args.output.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n")
    print(f"Recorded {len(fixture[args.engine])} {args.engine} completions in {args.output}")


if __name__ == "__main__":
    main()
