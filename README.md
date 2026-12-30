# vLLM serving lab

Why does a short request sometimes wait behind a long one? Follow five requests through a CPU scheduler, then measure a local [vLLM](https://github.com/vllm-project/vllm) server with controlled changes to concurrency and prompt reuse. The CPU trace exposes individual cache pages. The GPU benchmark measures actual latency and throughput on a separate workload.

![Alex and Priya share three KV pages. Under memory pressure a paused request rebuilds its cache. A separate GPU trial compares server counters before and after eight requests.](docs/architecture.svg)

## Run the CPU experiments

Use Python 3.11 or newer. The simulation and all tests run offline with the standard library.

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v
python -B lab.py
python -B lab.py --scenario pressure
python -B lab.py --scenario shared --json
```

Each step has a **token budget**, a limit on active sequences and a pool of fixed-size key/value (KV) pages. Prefill turns a prompt into cached rows and predicts the first output token. Decode processes the last emitted token to predict the next. The final output needs no further KV write. An asterisk in the trace marks an emission.

| Experiment | What to inspect |
| --- | --- |
| `continuous` versus `fixed` | With three slots, Sam finishes on step 3 and Priya on step 5. Maya and Leo can start on steps 4 and 6. Waiting for the original cohort to finish takes 13 steps overall instead of 8. Both modes write 29 KV rows. |
| `chunked` | On step 2, two decodes each take one token. Priya gets the other 8,190 of 8,192. Her 20,000-token prompt takes chunks of 8,190, 8,190 and 3,620. |
| `shared` versus `changed` | In step 2, Priya reads physical pages 0, 1, 2 and 5. The first three pages already hold 192 tokens. Changing just the first token invalidates the whole prefix. |
| `pressure` versus `roomy` | Five pages force Sam to release his cache on step 4. Four KV rows are computed again. His emissions occur on steps 1, 6, 7 and 8. Eight pages avoid that pause and produce the same output. |

In JSON, `requests` records output token IDs, emission steps, first-token delay in steps (including the arrival step) and the longest gap between emissions. `trace` records the pages in logical reading order and occupancy before completion frees pages. `processed` counts actual writes including recomputation. A rebuild event can include a fresh decode input after replay, so `recomputed` counts only previously computed positions.

### What the CPU model does

- Requests arrive in order. Active decodes go first, then partial prefills and new admissions. Finished slots reopen on the next step. Fixed cohorts add a barrier between groups.
- Full blocks become reusable on the next step. Each lookup requires both the same predecessor and the same block contents. One prompt token is always left for logits. Shared pages remain pinned until their last reader leaves. Idle pages can be recycled in release order.
- When the oldest job needs space, the scheduler can pause a newer job that has not advanced this step. Its token history survives. Rebuilding can reuse complete prompt blocks if enabled. The pressure pair turns reuse off to isolate recomputation.
- A small deterministic attention head projects token IDs and positions into keys and values, reads the final query against the logical sequence and quantizes its result. The tests compare paged output against full recomputation. This model illustrates scheduling and cache correctness. It has no learned language ability, GPU kernels or timing model.

### Size the cache

Subtract weights, workspace and any reservation from device memory. Round each request up to a whole page. For $`n`$ tokens, $`b`$ tokens per page and $`k`$ KiB per token, the cost in KiB is

```math
C = \left\lceil \frac{n}{b} \right\rceil b k.
```

An 80 GiB device with 52 GiB of weights and 4 GiB of workspace leaves 24 GiB. With 64-token pages and 64 KiB per token, 30,000 tokens occupy 469 pages or 1,921,024 KiB. That fits **13** requests. At 32,768 tokens, each uses exactly 2 GiB and **12** fit. These are idealized capacity estimates for independent sequences with no additional overhead. The page size is an experiment setting.

```sh
python -c "from lab import capacity; print(capacity(tokens=32768, reserved_gib=8))"
```

## Measure a local GPU server

Use a separate Linux environment with a compatible NVIDIA GPU. The tested configuration used Python 3.13, vLLM 0.35.0, a GeForce RTX 4080 SUPER and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) on WSL2. The first server start may download model weights. The benchmark client uses the local tokenizer cache. No API key is required.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 18765 \
  --max-model-len 2048 --max-num-batched-tokens 256 --max-num-seqs 8 \
  --enable-prefix-caching --gpu-memory-utilization 0.35 --enforce-eager
```

The explicit memory fraction limits this small experiment on a shared workstation. Choose a value that fits your hardware. Keep the server idle and dedicated to this experiment. Once it is ready, open a second shell in the same directory.

```sh
source .venv/bin/activate
python -B native.py > baseline.json
python -B native.py --concurrency 2 > concurrency.json
python -B native.py --prefix 0 --suffix 384 > distinct.json
```

Each invocation launches [vllm bench serve](https://docs.vllm.ai/en/stable/cli/bench/serve/) with eight synthetic requests, 384 input tokens and 32 output tokens by default. A fresh cache salt isolates trials while allowing reuse within a trial. The default prefix is 128 tokens. The last command holds input length constant and removes the shared prefix. Diagnostics go to stderr. The JSON on stdout combines client results and changes in [server metrics](https://docs.vllm.ai/en/stable/usage/metrics/).

| Symptom | Check first | Controlled change |
| --- | --- | --- |
| Slow first token | Client TTFT and server queue and prefill means | Reduce concurrency with prompts unchanged. |
| Uneven generation | Mean and p99 inter-token latency (ITL) | Restart with a different `--max-num-batched-tokens`, then repeat the same inputs. |
| Generation pauses | Preemption counter and sampled KV usage | Reduce `--max-num-seqs` and remeasure. |
| Repeated prompts stay slow | Prefix hit tokens divided by queried tokens | Keep stable material first, then vary the suffix. |

The client samples KV use about every 200 ms. Short spikes may escape sampling. It derives server means from changes in histogram sums and counts, rejects multiple series, resets and inconsistent counts, and times out after five minutes. Eight requests are a smoke test. Use repeated runs and representative lengths before making capacity decisions. Stop the server with Ctrl+C.

## Code map

| File | Role |
| --- | --- |
| [lab.py](lab.py) | Builds seven workloads, sizes memory and prints step traces or JSON. |
| [scheduler.py](scheduler.py) | Admits requests, distributes token budgets, handles preemption and records results. |
| [cache.py](cache.py) | Maps logical blocks to physical pages, tracks shared copies and computes attention. |
| [native.py](native.py) | Runs the independent local vLLM benchmark and checks metric deltas. |
| [test_lab.py](test_lab.py) | Checks the illustrated cases, duplicate page eviction and randomized equivalence. |
| [test_native.py](test_native.py) | Tests benchmark arguments, counter parsing, isolation and failure handling offline. |
| [requirements.txt](requirements.txt) and [requirements-gpu.txt](requirements-gpu.txt) | Separate CPU and optional GPU environments. |
| [docs/architecture.svg](docs/architecture.svg) | Shows the shared and pressure traces and the GPU measurement sequence. |

See the upstream guides to [prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/) and [tuning](https://docs.vllm.ai/en/latest/configuration/optimization/) for the production engine.
