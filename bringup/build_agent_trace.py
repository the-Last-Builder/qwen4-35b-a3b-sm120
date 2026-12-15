#!/usr/bin/env python3
"""Build a Qwen4 replay from anonymized 512-token tool-agent prefix hashes."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

BLOCK = 512
MODEL = "/models/Qwen4-35B-A3B-FP8"
WORDS = [
    "read",
    "write",
    "open",
    "close",
    "check",
    "list",
    "inspect",
    "return",
    "find",
    "count",
    "search",
    "match",
    "filter",
    "sort",
    "load",
    "save",
    "run",
    "call",
    "build",
    "test",
    "verify",
    "update",
    "create",
    "remove",
    "add",
    "change",
    "move",
    "copy",
    "show",
    "file",
    "path",
    "name",
    "size",
    "value",
    "key",
    "record",
    "code",
    "result",
    "data",
    "table",
    "row",
    "text",
    "source",
    "output",
    "input",
    "query",
    "response",
    "index",
    "page",
    "status",
    "report",
    "error",
    "action",
    "task",
    "tool",
    "user",
    "message",
    "field",
    "line",
    "number",
    "request",
    "event",
    "version",
    "system",
    "log",
    "order",
    "type",
    "time",
    "sample",
    "function",
    "project",
    "local",
    "remote",
    "service",
    "account",
    "process",
    "success",
    "failure",
    "state",
    "object",
    "resource",
]


def tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)


def select(rows, start, count):
    # Take a contiguous window in the length-filtered trace, without retiming bursts.
    eligible = [
        (i, row)
        for i, row in enumerate(rows)
        if 1024 <= row["input_length"] <= 12288
        and 16 <= row["output_length"] <= 512
        and row["input_length"] + row["output_length"] <= 15872
    ]
    window = eligible[start : start + count]
    if start < 0 or len(window) != count or count < 2:
        raise ValueError(
            f"Cannot select {count} rows at {start} from {len(eligible)} eligible rows"
        )
    return window


def build(window, tok):
    # Leading spaces prevent cross-word BPE merges. Use only verified single-token
    # pieces, and check the *whole* prompt against the intended ID sequence.
    pieces = {}
    for word in WORDS:
        ids = tok.encode(" " + word, add_special_tokens=False)
        if len(ids) == 1:
            pieces[ids[0]] = " " + word
    vocab = list(pieces)
    if len(vocab) < 32:
        raise ValueError("Insufficient single-token words for block reconstruction")
    blocks = {}
    origin = window[0][1]["timestamp"]
    for index, row in window:
        n = row["input_length"]
        if len(row["hash_ids"]) != math.ceil(n / BLOCK):
            raise ValueError(f"Row {index}: expected {math.ceil(n / BLOCK)} hash IDs")
        ids = []
        for key in row["hash_ids"]:
            if key not in blocks:
                stream = hashlib.shake_256(str(key).encode("ascii")).digest(BLOCK)
                blocks[key] = [vocab[b % len(vocab)] for b in stream]
            ids.extend(blocks[key])
        ids = ids[:n]
        prompt = "".join(pieces[token] for token in ids)
        if tok.encode(prompt, add_special_tokens=False) != ids:
            raise ValueError(f"Row {index}: tokenizer changed reconstructed tokens")
        yield {
            **row,
            "source_index": index,
            "offset_ms": row["timestamp"] - origin,
            "prompt": prompt,
        }


def stats(trace):
    hashes = [key for r in trace for key in r["hash_ids"]]
    # Unlike simple deduplication, count a reusable full block only when every
    # ancestor is also identical, and exclude the last incomplete block.
    prefixes = [
        tuple(r["hash_ids"][: i + 1]) for r in trace for i in range(r["input_length"] // BLOCK)
    ]
    result = {
        "requests": len(trace),
        "source_first": trace[0]["source_index"],
        "source_last": trace[-1]["source_index"],
        "block_tokens": BLOCK,
        "original_duration_s": trace[-1]["offset_ms"] / 1000,
        "hash_reuse_ratio": 1 - len(set(hashes)) / len(hashes),
        "prefix_block_reuse_ratio": 1 - len(set(prefixes)) / len(prefixes),
    }
    for field in ("input_length", "output_length"):
        sizes = sorted(r[field] for r in trace)
        result[field] = {
            "min": sizes[0],
            "p50": sizes[math.ceil(len(sizes) * 0.50) - 1],
            "p95": sizes[math.ceil(len(sizes) * 0.95) - 1],
            "max": sizes[-1],
            "total": sum(sizes),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("/data/nvme2/lvjf/data/toolagent_high_density_4k.jsonl")
    )
    parser.add_argument("--output", type=Path, default=Path("agent_trace_pro6000.jsonl"))
    parser.add_argument("--tokenizer", default=MODEL)
    parser.add_argument("--start", type=int, default=0, help="Offset in the length-filtered source")
    parser.add_argument("--count", type=int, default=180)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    window = select(map(json.loads, raw.splitlines()), args.start, args.count)
    trace = list(build(window, tokenizer(args.tokenizer)))
    report = stats(trace)
    if report["prefix_block_reuse_ratio"] < 0.40:
        raise ValueError("Selected window has less than 40% full prefix block reuse")
    if any(a["offset_ms"] > b["offset_ms"] for a, b in itertools.pairwise(trace)):
        raise ValueError("Non-monotonic input timestamps")
    args.output.write_text("".join(json.dumps(row) + "\n" for row in trace))
    report.update(
        source_sha256=hashlib.sha256(raw).hexdigest(),
        trace_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
    )
    args.output.with_suffix(".stats.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
