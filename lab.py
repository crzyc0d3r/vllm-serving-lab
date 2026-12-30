"""Reproduce the scheduling experiments, or dump the complete trace as JSON."""

import argparse
import json
from math import ceil

from scheduler import Request, run


def capacity(*, gpu_gib=80, weights_gib=52, workspace_gib=4, reserved_gib=0,
             tokens=30_000, kib_per_token=64, page_size=64):
    """Count whole conversations, including tail padding, on a single device."""
    if min(tokens, kib_per_token, page_size) <= 0 or min(
        gpu_gib, weights_gib, workspace_gib, reserved_gib
    ) < 0:
        raise ValueError("invalid memory or sequence dimensions")
    available = gpu_gib - weights_gib - workspace_gib - reserved_gib
    if available < 0:
        raise ValueError("weights and reservations exceed device capacity")
    pages = ceil(tokens / page_size)
    cost = pages * page_size * kib_per_token
    return dict(cache_gib=available, pages=pages, per_request_kib=cost,
                conversations=int(available * 1024**2 // cost))


def examples():
    lineup = [Request(name, (i, i + 1), limit) for i, (name, limit) in enumerate(
        [("Alex", 8), ("Sam", 3), ("Priya", 5), ("Maya", 5), ("Leo", 3)])]
    busy = [Request("Alex", (1, 2), 5), Request("Maya", (3, 4), 5),
            Request("Priya", tuple(range(20_000)), 2, arrival=2)]
    prefix = tuple(range(192))
    shared = [Request("Alex", prefix + (20,) * 64, 3),
              Request("Priya", prefix + (21,) * 64, 2, arrival=2)]
    changed = Request("Priya", (999,) + shared[1].prompt[1:], 2, arrival=2)
    pressure = [Request("Alex", (1, 2, 3, 4), 5), Request("Sam", (5, 6, 7, 8), 4)]
    return {
        "continuous": run(lineup),
        "fixed": run(lineup, fixed=True),
        "chunked": run(busy, size=64, blocks=320, budget=8192),
        "shared": run(shared, size=64, budget=512),
        "changed": run([shared[0], changed], size=64, budget=512),
        "pressure": run(pressure, size=2, blocks=5, reuse=False),
        "roomy": run(pressure, size=2, blocks=8, reuse=False),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("continuous", "fixed", "chunked",
                        "shared", "changed", "pressure", "roomy"))
    parser.add_argument("--json", action="store_true", help="include physical page IDs")
    args = parser.parse_args()
    runs = examples()
    if args.scenario:
        runs = {args.scenario: runs[args.scenario]}
    if args.json:
        print(json.dumps(dict(memory=capacity(), runs=runs), indent=2))
        return
    print("Case         Steps   KV writes   Reused   Rebuilt   Pauses   Peak pages")
    for name, result in runs.items():
        print(f"{name:12} {result['steps']:5} {result['processed']:11} "
              f"{result['reused']:8} {result['recomputed']:9} "
              f"{result['preemptions']:8} {result['peak_pages']:12}")
    mem = capacity()
    print(f"\n{mem['cache_gib']} GiB of KV space fits {mem['conversations']} "
          f"requests of {mem['pages']} pages each.")
    if args.scenario:
        print("\nStep / pages in use / work (an asterisk marks a sampled token)")
        for row in runs[args.scenario]["trace"]:
            actions = [f"{e['name']} {e['phase']} {e['tokens']}"
                       + ("*" if "emitted" in e else "") for e in row["events"]]
            print(f"{row['step']:4}   {row['used']:12}   " + ", ".join(actions))


if __name__ == "__main__":
    main()
