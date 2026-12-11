"""Load generator for OpenAI-compatible LLM servers (vLLM, SGLang, TGI, ...).

Sends streaming completion requests at a fixed concurrency and records, per request:
time to first token (TTFT), time per output token (TPOT), end-to-end latency and
token counts. Writes one JSONL row per request and one summary row per run.

Example:
    uv run python -m bench.loadgen --url http://localhost:8000 --model Qwen/Qwen3-4B \
        --concurrency 1 4 16 64 --requests 200 --prompt-tokens 512 --max-tokens 128 \
        --gpu-hour-usd 1.10 --tag a100-bf16
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

# Plain words make prompt length roughly predictable (~1 token per word for common English words).
WORDS = (
    "the system measures latency under load while the server batches requests and the "
    "scheduler decides which sequences run next on the accelerator memory budget"
).split()


@dataclass
class RequestResult:
    run_tag: str
    concurrency: int
    request_id: int
    ok: bool
    error: str
    start_s: float
    ttft_s: float
    e2e_s: float
    output_tokens: int
    tpot_s: float
    prompt_tokens: int = 0  # as counted by the server's tokenizer


def make_prompt(n_words: int, rng: random.Random) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


async def one_request(client: httpx.AsyncClient, args, prompt: str, request_id: int,
                      concurrency: int, t0: float) -> RequestResult:
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,  # vLLM extension: always generate max_tokens, so runs are comparable
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first = None
    chunks = 0
    usage_tokens = None
    usage_prompt = 0
    try:
        async with client.stream("POST", f"{args.url}/v1/completions", json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data.strip() == "[DONE]":
                    break
                msg = json.loads(data)
                if msg.get("usage"):
                    usage_tokens = msg["usage"].get("completion_tokens")
                    usage_prompt = msg["usage"].get("prompt_tokens") or 0
                choices = msg.get("choices") or []
                if choices and choices[0].get("text"):
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
        end = time.perf_counter()
        out = usage_tokens if usage_tokens is not None else chunks
        ttft = (first or end) - start
        tpot = (end - (first or end)) / (out - 1) if out > 1 else 0.0
        return RequestResult(args.tag, concurrency, request_id, True, "", start - t0,
                             ttft, end - start, out, tpot, usage_prompt)
    except Exception as exc:  # record failures instead of crashing the run
        end = time.perf_counter()
        return RequestResult(args.tag, concurrency, request_id, False, repr(exc)[:200],
                             start - t0, 0.0, end - start, 0, 0.0)


def level_rng(args, concurrency: int) -> random.Random:
    # A separate seed for every tag, shape and concurrency level, so no level reuses another
    # level's prompts. Reused prompts would hit vLLM's prefix cache and skip the prefill work.
    return random.Random(f"{args.seed}|{args.tag}|{args.prompt_tokens}|{concurrency}")


def prefix_cache_counters(url: str) -> tuple[float, float] | None:
    """(queries, hits) in tokens from vLLM's /metrics, or None if the server doesn't report them."""
    try:
        text = httpx.get(f"{url}/metrics", timeout=10).text
    except Exception:
        return None
    q = h = None
    for line in text.splitlines():
        name, _, value = line.rpartition(" ")
        if name.startswith("vllm:prefix_cache_queries_total"):
            q = (q or 0.0) + float(value)
        elif name.startswith("vllm:prefix_cache_hits_total"):
            h = (h or 0.0) + float(value)
    return (q, h) if q is not None and h is not None else None


async def run_level(args, concurrency: int) -> list[RequestResult]:
    rng = level_rng(args, concurrency)
    prompts = [make_prompt(args.prompt_tokens, rng) for _ in range(args.requests)]
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(args.requests):
        queue.put_nowait(i)
    results: list[RequestResult] = []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(args.timeout)
    t0 = time.perf_counter()
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        async def worker():
            while True:
                try:
                    i = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                results.append(await one_request(client, args, prompts[i], i, concurrency, t0))

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(p) - 1]


def summarize(args, concurrency: int, results: list[RequestResult], cache_hit_pct="") -> dict:
    ok = [r for r in results if r.ok]
    wall = max((r.start_s + r.e2e_s for r in results), default=0.0) - min(
        (r.start_s for r in results), default=0.0)
    out_tokens = sum(r.output_tokens for r in ok)
    tok_s = out_tokens / wall if wall > 0 else 0.0
    row = {
        "tag": args.tag,
        "model": args.model,
        "concurrency": concurrency,
        "requests": len(results),
        "failed": len(results) - len(ok),
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "mean_prompt_tokens_actual": round(statistics.mean([r.prompt_tokens for r in ok]), 1) if ok else 0.0,
        "prefix_cache_hit_pct": cache_hit_pct,
        "wall_s": round(wall, 3),
        "req_per_s": round(len(ok) / wall, 3) if wall > 0 else 0.0,
        "output_tok_per_s": round(tok_s, 1),
    }
    for name, vals in (("ttft", [r.ttft_s for r in ok]), ("tpot", [r.tpot_s for r in ok]),
                       ("e2e", [r.e2e_s for r in ok])):
        for p in (50, 95, 99):
            row[f"{name}_p{p}_ms"] = round(pct(vals, p) * 1000, 1)
    if args.gpu_hour_usd and tok_s > 0:
        row["usd_per_1m_output_tokens"] = round(args.gpu_hour_usd * args.gpus / 3600 / tok_s * 1e6, 3)
    return row


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--requests", type=int, default=200, help="requests per concurrency level")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--gpu-hour-usd", type=float, default=0.0, help="price of one GPU-hour, for cost per token")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--tag", default="run", help="label for this configuration, e.g. a100-fp8")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.csv"
    for c in args.concurrency:
        before = prefix_cache_counters(args.url)
        results = await run_level(args, c)
        after = prefix_cache_counters(args.url)
        hit_pct = ""
        if before and after and after[0] > before[0]:
            hit_pct = round(100 * (after[1] - before[1]) / (after[0] - before[0]), 1)
            if hit_pct > 5:
                print(f"WARNING {args.tag} c={c}: {hit_pct}% of prompt tokens came from the prefix cache",
                      file=sys.stderr)
        with open(out / f"{args.tag}_c{c}.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(asdict(r)) + "\n")
        row = summarize(args, c, results, hit_pct)
        new = not summary_path.exists()
        with open(summary_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(json.dumps(row))


if __name__ == "__main__":
    asyncio.run(main())
