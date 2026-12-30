"""Run vLLM's benchmark against a dedicated local server and measure its counters."""

import argparse
import http.client
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid


LATENCIES = {
    "queue": "request_queue_time_seconds",
    "prefill": "request_prefill_time_seconds",
    "ttft": "time_to_first_token_seconds",
    "itl": "inter_token_latency_seconds",
}
CACHE = "kv_cache_usage_perc"
FIELDS = {
    CACHE, "prefix_cache_hits_total", "prefix_cache_queries_total",
    "num_preemptions_total", "generation_tokens_total",
} | {name + suffix for name in LATENCIES.values() for suffix in ("_sum", "_count")}


def parse_metrics(text):
    """Read the selected single-engine samples from vLLM's Prometheus text."""
    samples = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        metric, _, raw = line.rpartition(" ")
        name = metric[5:].split("{", 1)[0]
        if name not in FIELDS:
            continue
        if name in samples:
            raise ValueError(f"Multiple {name} series. Use one model and one engine.")
        value = float(raw)
        if not math.isfinite(value) or value < 0 or (name == CACHE and value > 1):
            raise ValueError(f"Invalid {name} sample")
        samples[name] = value
    missing = FIELDS - samples.keys()
    if missing:
        raise ValueError(f"Missing vLLM metrics: {sorted(missing)}")
    return samples


def scrape(port):
    # No proxies or redirects. The target is always on this machine.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"/metrics returned HTTP {response.status}")
        return parse_metrics(response.read().decode("utf-8"))
    finally:
        conn.close()


def summarize(before, after, peak, result, expected):
    """Use differences of histogram sums and counts, excluding past requests."""
    if result["completed"] != expected or result["failed"] != 0:
        raise ValueError("Benchmark did not complete every request")
    delta = {k: after[k] - before[k] for k in FIELDS - {CACHE}}
    if any(change < 0 for change in delta.values()):
        raise ValueError("Counters decreased. Check for a server restart.")
    means = {}
    for label, name in LATENCIES.items():
        count = delta[name + "_count"]
        if label != "itl" and count != expected:
            raise ValueError(f"Unexpected {label} count. Use a dedicated idle server.")
        means[label + "_ms"] = 1000 * delta[name + "_sum"] / count if count else None
    if delta["generation_tokens_total"] != result["total_output_tokens"]:
        raise ValueError("Server and client output token counts disagree")
    queries = delta["prefix_cache_queries_total"]
    hits = delta["prefix_cache_hits_total"]
    if hits > queries:
        raise ValueError("Prefix hits exceed queried tokens")
    return {
        "client": {key: result[key] for key in (
            "completed", "failed", "duration", "total_input_tokens", "total_output_tokens",
            "output_throughput", "mean_ttft_ms", "p99_ttft_ms", "mean_itl_ms", "p99_itl_ms",
        )},
        "server": {
            "mean": means,
            "preemptions": delta["num_preemptions_total"],
            "prefix_hit_tokens": hits,
            "prefix_query_tokens": queries,
            "prefix_hit_fraction": hits / queries if queries else None,
            "kv_usage_fraction": {
                "before": before[CACHE], "sampled_max": peak, "after": after[CACHE],
            },
        },
    }


def cli_command(args, directory):
    # One salt per trial lets prompts share blocks without reusing earlier trials.
    return [
        "vllm", "bench", "serve", "--backend", "openai",
        "--base-url", f"http://127.0.0.1:{args.port}", "--endpoint", "/v1/completions",
        "--model", args.model, "--dataset-name", "random", "--seed", "17",
        "--random-prefix-len", str(args.prefix), "--random-input-len", str(args.suffix),
        "--random-output-len", str(args.output), "--ignore-eos",
        "--num-prompts", str(args.requests), "--max-concurrency", str(args.concurrency),
        "--extra-body", json.dumps({"cache_salt": uuid.uuid4().hex}),
        "--ready-check-timeout-sec", "0", "--num-warmups", "0", "--disable-tqdm",
        "--save-result", "--result-dir", directory, "--result-filename", "bench.json",
    ]


def run(args):
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    env.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
               NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", NETRC=os.devnull)
    before = scrape(args.port)
    peak = before[CACHE]
    with tempfile.TemporaryDirectory() as directory:
        command = cli_command(args, directory)
        deadline = time.monotonic() + 300
        with subprocess.Popen(command, env=env, stdout=sys.stderr) as process:
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Benchmark exceeded five minutes")
                    time.sleep(0.2)
                    peak = max(peak, scrape(args.port)[CACHE])
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode:
                raise RuntimeError(f"vllm bench serve exited with {process.returncode}")
        after = scrape(args.port)
        result = json.loads(Path(directory, "bench.json").read_text(encoding="utf-8"))
    report = summarize(before, after, max(peak, after[CACHE]), result, args.requests)
    return {"workload": vars(args), **report}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--prefix", type=int, default=128, help="Shared input tokens")
    parser.add_argument("--suffix", type=int, default=256, help="Random input tokens")
    parser.add_argument("--output", type=int, default=32, help="Requested output tokens")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Expected a port from 1 to 65535")
    if min(args.requests, args.concurrency, args.suffix) < 1 or args.prefix < 0:
        parser.error("Use positive counts and a nonnegative prefix length")
    if args.output < 2:
        parser.error("Use at least two output tokens to measure inter-token latency")
    return args


if __name__ == "__main__":
    try:
        print(json.dumps(run(options()), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException) as exc:
        sys.exit(f"Benchmark failed: {exc}")
