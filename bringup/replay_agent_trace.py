#!/usr/bin/env python3
"""Open-loop Qwen4 completions replay; preserve trace bursts and validate SSE usage."""

import argparse
import asyncio
import hashlib
import itertools
import json
import math
from pathlib import Path
from time import perf_counter

import aiohttp


def quantiles(name, values):
    ordered = sorted(values)
    return {
        f"{name}_p{p}_ms": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None
        for p in (50, 95, 99)
    }


def schedule(rows, target_rps):
    offsets = [(r["offset_ms"] - rows[0]["offset_ms"]) / 1000 for r in rows]
    if offsets[-1] <= 0 or offsets != sorted(offsets):
        raise ValueError("Replay needs monotonic offsets and nonzero duration")
    if target_rps is not None:
        if not math.isfinite(target_rps) or target_rps <= 0:
            raise ValueError("target-rps must be positive")
        scale = len(rows) / (target_rps * offsets[-1])
        offsets = [t * scale for t in offsets]
    return offsets


async def completion(session, body, start):
    times, text, ids = [], [], []
    usage = finish = None
    async with session.post("/v1/completions", json=body) as response:
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {(await response.text())[:500]}")
        async for raw in response.content:
            if not raw.startswith(b"data:"):
                continue
            event = raw[5:].strip()
            if event == b"[DONE]":
                break
            chunk = json.loads(event)
            if chunk.get("error"):
                raise ValueError(str(chunk["error"])[:500])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("text") or ""
                new_ids = choice.get("token_ids") or []
                finish = choice.get("finish_reason") or finish
                output = new_ids if body.get("return_token_ids") else delta
                if output:
                    times.append(perf_counter())
                text.append(delta)
                ids.extend(new_ids)
        else:
            raise ValueError("Stream ended without [DONE]")
    end = perf_counter()
    if not usage or not times or finish not in ("length", "stop"):
        raise ValueError(f"Missing SSE usage, output or finish reason: {usage}, {finish}")
    n = usage["completion_tokens"]
    if body.get("return_token_ids") and len(ids) != n:
        raise ValueError(f"Received {len(ids)} output ids; server reported {n}")
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": n,
        "finish_reason": finish,
        "ttft_ms": 1000 * (times[0] - start),
        "tpot_ms": 1000 * (times[-1] - times[0]) / (n - 1) if n > 1 else None,
        "e2e_ms": 1000 * (end - start),
        "token_events": len(times),
        "itl_ms": [1000 * (b - a) for a, b in itertools.pairwise(times)],
        "text_sha256": hashlib.sha256("".join(text).encode()).hexdigest(),
        "token_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest() if ids else None,
    }


def summarize(results, duration, wall, max_inflight, peak):
    ok = [r for r in results if "error" not in r]
    prompts = sum(r["prompt_tokens"] for r in ok)
    outputs = sum(r["output_tokens"] for r in ok)
    summary = {
        "requests": len(results),
        "ok": len(ok),
        "errors": len(results) - len(ok),
        "arrival_duration_s": duration,
        "wall_s": wall,
        "scheduled_rps": len(results) / duration,
        "completed_rps": len(ok) / wall,
        "max_inflight": max_inflight,
        "total_prompt_tokens": prompts,
        "total_output_tokens": outputs,
        "agg_prompt_tok_s": prompts / wall,
        "agg_output_tok_s": outputs / wall,
        "peak_gpu_vram_mib": peak,
        "token_events": sum(r["token_events"] for r in ok),
    }
    for name in ("ttft", "tpot", "e2e", "schedule_lag"):
        key = name + "_ms"
        records = results if name == "schedule_lag" else ok
        summary.update(quantiles(name, [r[key] for r in records if r[key] is not None]))
    summary.update(quantiles("itl", [t for r in ok for t in r["itl_ms"]]))
    median = summary["tpot_p50_ms"]
    summary["single_stream_decode_tok_s"] = 1000 / median if median else None
    return summary


async def replay(args, session, rows):
    offsets = schedule(rows, args.target_rps)
    bodies = [
        {
            "model": args.model,
            "prompt": row["prompt"],
            "temperature": 0.0,
            "max_tokens": row["output_length"],
            "ignore_eos": args.ignore_eos,
            "skip_special_tokens": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        for row in rows
    ]
    if args.return_token_ids:
        for body in bodies:
            body["return_token_ids"] = True
    for i in range(args.warmup):
        await completion(session, bodies[i % len(rows)], perf_counter())
    if args.reset_cache:
        endpoint = {"sglang": "/flush_cache", "vllm": "/reset_prefix_cache"}[args.reset_cache]
        async with session.post(endpoint) as response:
            response.raise_for_status()
            if args.reset_cache == "vllm" and not (await response.json())["success"]:
                raise ValueError("vLLM could not clear prefix cache")

    peak = None
    if args.gpu_index is not None:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu_index)

        async def monitor():
            nonlocal peak
            while True:
                used = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20
                peak = max(peak or 0, used)
                await asyncio.sleep(0.05)

        sampler = asyncio.create_task(monitor())
    inflight = max_inflight = 0
    base = perf_counter()

    async def dispatch(row, body, offset):
        nonlocal inflight, max_inflight
        await asyncio.sleep(max(0, base + offset - perf_counter()))
        start = perf_counter()
        inflight += 1
        max_inflight = max(inflight, max_inflight)
        result = {
            "source_index": row["source_index"],
            "scheduled_s": offset,
            "schedule_lag_ms": 1000 * (start - base - offset),
        }
        try:
            result.update(await completion(session, body, start))
            if result["prompt_tokens"] != row["input_length"]:
                raise ValueError(
                    f"Expected {row['input_length']} prompt tokens; got {result['prompt_tokens']}"
                )
            if args.ignore_eos and result["output_tokens"] != row["output_length"]:
                raise ValueError(
                    f"Expected {row['output_length']} output tokens; got {result['output_tokens']}"
                )
        except (aiohttp.ClientError, TimeoutError, ValueError, KeyError) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            inflight -= 1
        return result

    try:
        results = await asyncio.gather(
            *(dispatch(*x) for x in zip(rows, bodies, offsets, strict=True))
        )
        wall = perf_counter() - base
    finally:
        if args.gpu_index is not None:
            sampler.cancel()
            try:
                await sampler
            except asyncio.CancelledError:
                pass
            finally:
                pynvml.nvmlShutdown()
    return {
        "summary": summarize(results, offsets[-1], wall, max_inflight, peak),
        "details": results,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=Path("agent_trace_pro6000.jsonl"))
    parser.add_argument(
        "--target-rps", type=float, help="Requests / scaled first-to-last arrival interval"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument(
        "--return-token-ids",
        action="store_true",
        help="Use SSE delta token IDs instead of text event times",
    )
    parser.add_argument(
        "--reset-cache", choices=["vllm", "sglang"], help="Clear prefix cache after warmup"
    )
    parser.add_argument("--gpu-index", type=int, help="Local NVML index to sample at 20 Hz")
    parser.add_argument("--limit", type=int, help="Replay a prefix for a capacity probe")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.trace.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()][: args.limit]
    if not rows or args.warmup < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Expected a nonempty trace, positive limit and nonnegative warmup")
    async with aiohttp.ClientSession(
        f"http://{args.host}:{args.port}",
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=600),
    ) as session:
        report = await replay(args, session, rows)
    report.update(settings=vars(args), trace_sha256=hashlib.sha256(raw).hexdigest())
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report["summary"], indent=2))
    if report["summary"]["errors"]:
        raise SystemExit(next(r["error"] for r in report["details"] if "error" in r))


if __name__ == "__main__":
    asyncio.run(main())
