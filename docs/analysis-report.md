# Quantitative Corpus Analysis Report

> **Source Artifacts:** `playground-2.json` (Loom v2 DAG, 19 MB) and `playground.jsonl` (Flat Trace, 191 KB)  
> **Reproducibility:** Run `python3 scripts/analyze_corpus.py` from the repository root to regenerate every metric below.

---

## 1. Executive Summary

This report quantifies the empirical distribution of node statuses, tree depth, model coverage, text lengths, and token-level log-probabilities across the **stochastic-semiotics** corpus. Under extreme sampling temperatures (`T ∈ {19.4, 28.0}`), the corpus exhibits a **mean token log-probability of `-6.4420`** (median `-5.9587`, range `[-19.6250, -0.6185]`), confirming operation deep inside the high-entropy stochastic regime.

---

## 2. Node & Record Status Distributions

```mermaid
pie showData
    title Loom v2 Node Status (playground-2.json, n=92)
    "completed" : 44
    "cancelled" : 38
    "null (uninitialized)" : 10
```

```mermaid
pie showData
    title Flat Trace Status (playground.jsonl, n=86)
    "completed" : 39
    "cancelled" : 47
```

### Depth × Status Breakdown (`playground-2.json`)

| Tree Depth | `completed` | `cancelled` | `null` | Total Nodes | Completion Rate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** (Root) | 1 | 0 | 0 | **1** | 100.0% |
| **1** | 3 | 0 | 0 | **3** | 100.0% |
| **2** | 22 | 3 | 0 | **25** | 88.0% |
| **3** | 17 | 35 | 10 | **62** | 27.4% |
| **4** | 1 | 0 | 0 | **1** | 100.0% |
| **Total** | **44** | **38** | **10** | **92** | **47.8%** |

> [!NOTE]
> Cancellations and `null`-status nodes cluster almost exclusively at **depth 3** (`45 / 62` nodes, 72.6%), indicating wide fan-out pruning during exploratory branching.

---

## 3. Token-Level Log-Probability Distribution

Across the **39 nodes** carrying `logprobs` arrays (`15,638` total token observations), the floor-binned log-probability distribution is heavily centered between `-7.0` and `-4.0` nats:

```mermaid
xychart-beta
    title "Token Log-Probability Histogram (n=15,638, floor-binned)"
    x-axis ["-10..-9", "-9..-8", "-8..-7", "-7..-6", "-6..-5", "-5..-4", "-4..-3", "-3..-2", "-2..-1", "-1..0"]
    y-axis "Token Count" 0 --> 4000
    bar [1159, 1604, 2314, 2581, 3631, 2790, 1224, 270, 58, 7]
```

| Summary Statistic | Value (nats) |
| :--- | :---: |
| Total numeric `logprob` observations | `15,638` |
| Global minimum | `-19.6250` |
| Global maximum | `-0.6185` |
| Global mean | `-6.4420` |
| Global median | `-5.9587` |
| Node-level mean (min / mean / max) | `-8.8151` / `-6.4167` / `-4.9974` |

---

## 4. Generation Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> Seeded: High-entropy Unicode prompt + RNG seed
    Seeded --> Sampling: Apply penalties, T in {19.4, 28.0}, top_k/min_p/top_p
    Sampling --> Streaming: Emit token + top-N logprobs
    Streaming --> Completed: Reached max_tokens (256 or 412)
    Streaming --> Cancelled: Client abort / branch prune
    Seeded --> Uninitialized: Null status (Loom depth 3 only)
    Completed --> [*]
    Cancelled --> [*]
    Uninitialized --> [*]
```

---

## 5. Model & Output Length Comparison (`playground.jsonl`)

| Model | `completed` | `cancelled` | Mean Chars | Max Chars |
| :--- | :---: | :---: | :---: | :---: |
| `arcee-ai/Trinity-Large-TrueBase` | 37 | 47 | `280.0` | `1,432` |
| `meta-llama/Llama-3.1-8B` | 2 | 0 | `279.5` | `292` |

### Output Character-Length Histogram (`playground.jsonl`, `n = 86`)

```mermaid
xychart-beta
    title "JSONL Output Character Length Distribution (n=86)"
    x-axis ["0 chars", "1-200", "201-500", "501-1000", "1001+"]
    y-axis "Records" 0 --> 40
    bar [36, 3, 26, 19, 2]
```

> [!WARNING]
> **36 of 86** flat-trace records (`41.9%`) have empty output strings (`0 chars`), corresponding to immediately cancelled streams. Downstream entropy or script-transition analyses should explicitly filter to `status == "completed"` and `len(text) > 0`.
