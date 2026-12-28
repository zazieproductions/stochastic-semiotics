#!/usr/bin/env python3
"""Reproducible summary statistics for the stochastic-semiotics corpus.

Reads `playground-2.json` (Loom v2 DAG) and `playground.jsonl` (flat trace)
and prints verified counts, depth distributions, logprob histograms, and
per-model breakdowns. Uses only the Python standard library.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def compute_node_depths(nodes: list[dict]) -> dict[str, int]:
    by_id = {n["id"]: n for n in nodes}
    depths: dict[str, int] = {}
    for node in nodes:
        nid = node["id"]
        depth = 0
        cur = node
        while cur and cur.get("parent_id") is not None:
            depth += 1
            cur = by_id.get(cur["parent_id"])
        depths[nid] = depth
    return depths


def main() -> None:
    loom_path = ROOT / "playground-2.json"
    jsonl_path = ROOT / "playground.jsonl"

    with loom_path.open(encoding="utf-8") as f:
        loom = json.load(f)
    with jsonl_path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    nodes = loom["nodes"]
    depths = compute_node_depths(nodes)

    print("=== Loom v2 (playground-2.json) ===")
    print(f"Schema version: {loom['version']}")
    print(f"Total nodes:    {len(nodes)}")
    print(f"Statuses:       {dict(Counter(str(n.get('status')) for n in nodes))}")
    print(f"Models:         {dict(Counter(str(n.get('model')) for n in nodes))}")

    depth_status: dict[int, Counter] = defaultdict(Counter)
    for n in nodes:
        depth_status[depths[n["id"]]][str(n.get("status"))] += 1
    print("\nDepth x Status:")
    for d in sorted(depth_status):
        print(f"  depth {d}: {dict(depth_status[d])}")

    all_lp: list[float] = []
    node_means: list[float] = []
    for n in nodes:
        lps = n.get("logprobs")
        if isinstance(lps, list) and lps:
            vals = [e["logprob"] for e in lps if isinstance(e.get("logprob"), (int, float))]
            if vals:
                all_lp.extend(vals)
                node_means.append(statistics.mean(vals))

    print("\nLogprob Telemetry:")
    print(f"  Numeric entries: {len(all_lp)}")
    print(f"  Global min/max:  {min(all_lp):.4f} / {max(all_lp):.4f}")
    print(f"  Global mean/med: {statistics.mean(all_lp):.4f} / {statistics.median(all_lp):.4f}")
    print(f"  Node mean range: {min(node_means):.4f} to {max(node_means):.4f}")

    buckets: Counter[int] = Counter()
    for v in all_lp:
        buckets[max(-10, min(0, int(math.floor(v))))] += 1
    print("  Histogram (floor-binned, clamped at -10):")
    for b in sorted(buckets):
        print(f"    [{b:>3}, {b + 1:>2}): {buckets[b]}")

    print("\n=== Flat Trace (playground.jsonl) ===")
    print(f"Total records:  {len(rows)}")
    print(f"Statuses:       {dict(Counter(r.get('status') for r in rows))}")
    print(f"Unique prompts: {len({r.get('prompt') for r in rows})}")

    model_status: dict[str, Counter] = defaultdict(Counter)
    model_lens: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        model = r.get("request", {}).get("model", "unknown")
        model_status[model][r.get("status", "unknown")] += 1
        model_lens[model].append(len(r.get("text", "")))

    print("\nBy Model:")
    for model in sorted(model_status):
        lens = model_lens[model]
        print(
            f"  {model}: {dict(model_status[model])}, "
            f"len avg={statistics.mean(lens):.1f}, max={max(lens)}"
        )


if __name__ == "__main__":
    main()
