# Stochastic Semiotics — The Semiotic Noise Floor

> An experimental corpus investigating high-temperature autoregressive sampling, Unicode/glyph perturbation resilience, and token-level log-probability collapse across base language models (`arcee-ai/Trinity-Large-TrueBase` and `meta-llama/Llama-3.1-8B`). Using extreme-entropy sampling configurations (`T ∈ {19.4, 28.0}`) and a versioned Loom DAG artifact paired with a flat JSONL trace, this repository captures branching generation trees and per-token probability distributions at the boundary between coherent syntax and stochastic noise.

![Artifact Status](https://img.shields.io/badge/artifacts-validated-2ea44f?style=for-the-badge)
![Schema Version](https://img.shields.io/badge/loom_schema-v2-0969da?style=for-the-badge)
![Format](https://img.shields.io/badge/format-JSON%20%7C%20JSONL%20%7C%20PDF-8250df?style=for-the-badge)
![Models](https://img.shields.io/badge/models-Trinity--Large%20%7C%20Llama--3.1--8B-d97706?style=for-the-badge)
![License](https://img.shields.io/badge/license-unspecified-6e7781?style=for-the-badge)
![Research Phase](https://img.shields.io/badge/phase-1_exploratory_corpus-bf3989?style=for-the-badge)

---

## 1. System Architecture

This repository is a **static research artifact bundle** rather than an executable application. The diagram below maps the actual data flow represented by the on-disk artifacts: prompt construction, extreme-temperature autoregressive sampling, dual-format serialization (`playground-2.json` and `playground.jsonl`), and the accompanying ACS Infra Research Report PDF.

```mermaid
flowchart TD
    %% Color-coded node classes
    classDef ingest fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#1e3a8a
    classDef config fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef model fill:#f3e8ff,stroke:#7e22ce,stroke-width:2px,color:#4c1d95
    classDef storage fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#14532d
    classDef report fill:#ffe4e6,stroke:#be123c,stroke-width:2px,color:#881337
    classDef telemetry fill:#e0f2fe,stroke:#0369a1,stroke-width:2px,color:#0c4a6e

    subgraph Ingestion ["1. Prompt Ingestion Layer"]
        P1["5 Unique High-Entropy Prompts<br/>(Unicode glyphs, combining diacritics,<br/>cuneiform, hieroglyphs, emoji)"]:::ingest
    end

    subgraph Config ["2. Sampling & Perturbation Engine"]
        CFG1["Primary Config<br/>T=19.4, top_k=71, min_p=0.18<br/>top_p=1.0, max_tokens=412, logprobs=15"]:::config
        CFG2["Extreme Config<br/>T=28.0, top_k=430, min_p=0.51<br/>freq_pen=0.21, rep_pen=1.37, logprobs=61"]:::config
        CFG3["Llama Baseline Config<br/>top_k=88, top_p=0.46, max_tokens=256"]:::config
        RNG["86 Distinct RNG Seeds<br/>(blue_noise = false)"]:::config
    end

    subgraph Models ["3. Inference Targets"]
        M1["arcee-ai/Trinity-Large-TrueBase<br/>(85 Loom nodes)"]:::model
        M2["meta-llama/Llama-3.1-8B<br/>(2 Loom nodes)"]:::model
    end

    subgraph Storage ["4. On-Disk Artifact Storage"]
        L2["playground-2.json (19 MB)<br/>Loom v2 DAG: 92 nodes, depth 0–4<br/>parent-first ordering"]:::storage
        JL["playground.jsonl (191 KB)<br/>Flat trace: 86 records<br/>(39 completed, 47 cancelled)"]:::storage
    end

    subgraph Telemetry ["5. Probability Telemetry"]
        LP["Token-Level Logprobs<br/>39 nodes · 15,638 entries<br/>top-k candidates per token: 2–60"]:::telemetry
    end

    subgraph Output ["6. Research Documentation"]
        PDF["The Semiotic Noise Floor -<br/>ACS Infra Research Report.pdf<br/>(118 KB)"]:::report
    end

    P1 --> CFG1 & CFG2 & CFG3
    RNG --> CFG1 & CFG2 & CFG3
    CFG1 & CFG2 --> M1
    CFG3 --> M2
    M1 & M2 --> L2
    M1 & M2 --> JL
    L2 --> LP
    LP -.-> PDF
    JL -.-> PDF
```

---

## 2. Theoretical Model & Core Mechanics

### 2.1 High-Temperature Truncated Sampling Pipeline

Each generation record transforms raw model logits $z \in \mathbb{R}^{|V|}$ at step $t$ through sequential penalties, extreme temperature scaling, and multi-stage support truncation before categorical sampling:

$$z'_i = \frac{z_i}{\tau_{\text{rep}}(i)} - \alpha_p \cdot \mathbf{1}[c_i > 0] - \alpha_f \cdot c_i$$

$$p_i = \frac{\exp(z'_i / T)}{\sum_{j \in V} \exp(z'_j / T)}, \qquad T \in \{19.4,\; 28.0\}$$

Support truncation is then applied using the recorded parameters (`top_k`, `top_p`, `min_p`):

1. **Top-$k$ Filter:** Restrict candidates to the $k$ highest-probability tokens ($k \in \{71, 88, 430\}$).
2. **Min-$p$ Filter:** Retain only tokens satisfying $p_i \ge p_{\min} \cdot \max_j p_j$ ($p_{\min} \in \{0.18, 0.51\}$).
3. **Nucleus (Top-$p$) Filter:** Retain the minimal prefix whose cumulative mass exceeds $p_{\text{top}}$ ($p_{\text{top}} \in \{0.46, 1.0\}$).

> Because $T \gg 1$ flattens the softmax distribution toward uniform noise, `min_p` and `top_k` act as the dominant semantic stabilizers preventing pure uniform drift over $|V|$.

### 2.2 Loom v2 Tree Topology (`playground-2.json`)

The `playground-2.json` artifact stores generations as a single-rooted branching tree serialized in `parent-first; siblings by position, created_at, id` order:

```text
Depth 0 (Root)      :   1 node   █
Depth 1 (Branches)  :   3 nodes  ███
Depth 2 (Sub-trees) :  25 nodes  █████████████████████████
Depth 3 (Leaves)    :  62 nodes  ██████████████████████████████████████████████████████████████
Depth 4 (Deep leaf) :   1 node   █
─────────────────────────────────────────────────────────────────
Total               :  92 nodes  (44 completed · 38 cancelled · 10 null-status)
```

### 2.3 Artifact Schemas

#### `playground-2.json` (Loom v2)

```json
{
  "version": 2,
  "node_order": "parent-first; siblings by position, created_at, id",
  "loom": {
    "title": "<unicode glyph title>",
    "model": "arcee-ai/Trinity-Large-TrueBase",
    "last_generation_config": {
      "model": "arcee-ai/Trinity-Large-TrueBase",
      "max_tokens": 412,
      "temperature": 28,
      "logprobs": 61,
      "top_p": 1,
      "top_k": 430,
      "min_p": 0.51,
      "presence_penalty": 0.32,
      "frequency_penalty": 0.21,
      "repetition_penalty": 1.37,
      "seed": 1530044320,
      "blue_noise": false,
      "stop": null
    }
  },
  "nodes": [
    {
      "id": "<string>",
      "parent_id": "<string | null>",
      "text": "<generated text>",
      "status": "completed | cancelled | null",
      "position": 0,
      "model": "<model-id | null>",
      "seed": 1842157908,
      "generation_config": { "...": "..." },
      "logprobs": [
        { "token": "<str>", "logprob": "<float>", "top": ["..."] }
      ],
      "error": null,
      "generation_id": "<string | null>",
      "lane": "A | null",
      "from_split": false,
      "choice_index": 0,
      "created_at": "<timestamp>",
      "finish_reason": null,
      "stop_reason": null,
      "n_tokens": 412,
      "usage_source": null,
      "api_key_id": "<string | null>"
    }
  ]
}
```

#### `playground.jsonl` (Flat Trace)

Each of the **86 newline-delimited JSON objects** conforms to:

```json
{
  "prompt": "<high-entropy Unicode prompt string>",
  "request": {
    "model": "arcee-ai/Trinity-Large-TrueBase",
    "max_tokens": 412,
    "temperature": 19.4,
    "logprobs": 15,
    "top_p": 1,
    "top_k": 71,
    "min_p": 0.18,
    "presence_penalty": 0.32,
    "frequency_penalty": 0,
    "repetition_penalty": 1,
    "seed": 1842157908,
    "blue_noise": false,
    "stop": null
  },
  "status": "completed | cancelled",
  "text": "<generated string (0–1432 chars)>"
}
```

---

## 3. Performance & Benchmark Matrix

No executable benchmark harness ships in this repository. The table below documents the **verified empirical footprint and sampling statistics** extracted directly from the repository artifacts.

| Metric / Artifact | `playground-2.json` | `playground.jsonl` | `Research Report PDF` |
| :--- | :--- | :--- | :--- |
| **On-Disk Size** | `19 MB` | `191 KB` | `118 KB` |
| **Record / Node Count** | `92` tree nodes (`1` root) | `86` flat records | Static PDF document |
| **Completed / Cancelled / Null** | `44` / `38` / `10` | `39` / `47` / `0` | N/A |
| **Tree Depth (min / max)** | `0` / `4` | Flat (no parent links) | N/A |
| **Models Recorded** | `Trinity-Large-TrueBase` (`85`), `Llama-3.1-8B` (`2`), `null` (`5`) | `Trinity-Large-TrueBase`, `Llama-3.1-8B` | N/A |
| **Unique Prompts / Seeds** | `86` distinct RNG seeds | `5` unique prompts · `86` distinct seeds | N/A |
| **Logprob Telemetry Coverage** | `39` nodes · `15,638` token entries | Not stored in JSONL | N/A |
| **Logprobs Entries per Node** | `138` min / `412` max | N/A | N/A |
| **Top-$k$ Candidates per Token** | `{2: 5, 3: 15, 6: 9, 7: 8, 35: 1, 60: 1}` | N/A | N/A |
| **Text Character Length** | Variable (per node) | `0` min / `1,432` max / `280.0` avg | N/A |
| **Error Count** | `0` non-null `error` fields | N/A | N/A |

---

## 4. Color-Coded Developer Reference

> [!NOTE]
> This repository contains **data artifacts and a research PDF only** — there is no `package.json`, `pyproject.toml`, source code, CI workflow, or test suite. Inspection requires only standard Python 3 (`json`, `collections`) or `jq`.

> [!IMPORTANT]
> In `playground-2.json`, all `92` nodes have `finish_reason: null`, `stop_reason: null`, `usage_source: null`, and `from_split: false`. Downstream parsers must **not** rely on `finish_reason` to distinguish truncated outputs from completed generations; inspect `status` and `len(logprobs)` instead.

> [!WARNING]
> **Partial / Cancelled Streams:** Over half of `playground.jsonl` (`47 / 86` records, **54.7%**) and `38 / 92` Loom nodes (**41.3%**) carry `status: "cancelled"`. Naive aggregation across all records will heavily bias mean character length and entropy estimates downward (note `min text length = 0`).

> [!CAUTION]
> **Extreme Unicode & Combining Diacritics:** Prompt strings and sampled outputs contain dense zero-width joiners, combining diacritical marks, right-to-left markers, cuneiform, hieroglyphs, and replacement characters (`U+FFFD`). Always open files with explicit `encoding="utf-8"` and avoid terminal renderers or regexes that assume ASCII or single-codepoint grapheme clusters.

### 4.1 Quickstart Inspection Commands

```bash
# Inspect repository footprint
ls -lh

# Summarize playground.jsonl status counts and unique prompts
python3 -c "
import json
from collections import Counter
with open('playground.jsonl', encoding='utf-8') as f:
    rows = [json.loads(line) for line in f]
print('Total:', len(rows), 'Statuses:', Counter(r['status'] for r in rows))
print('Unique prompts:', len({r['prompt'] for r in rows}))
"

# Summarize playground-2.json Loom v2 node statistics
python3 -c "
import json
from collections import Counter
with open('playground-2.json', encoding='utf-8') as f:
    data = json.load(f)
nodes = data['nodes']
print('Version:', data['version'], '| Nodes:', len(nodes))
print('Models:', Counter(n.get('model') for n in nodes))
print('Statuses:', Counter(n.get('status') for n in nodes))
print('Total logprob entries:', sum(len(n['logprobs']) for n in nodes if isinstance(n.get('logprobs'), list)))
"
```

### 4.2 Sampling Configuration Reference

Observed parameter values extracted from `generation_config` (`playground-2.json`) and `request` (`playground.jsonl`):

| Parameter | Type | Observed Values | Notes / Constraints |
| :--- | :--- | :--- | :--- |
| `model` | `string` | `"arcee-ai/Trinity-Large-TrueBase"`, `"meta-llama/Llama-3.1-8B"` | Target base model identifier. |
| `max_tokens` | `integer` | `256`, `412` | Upper generation budget per call. |
| `temperature` | `float` | `19.4`, `28` | Extreme high-temperature regime ($T \gg 1$). |
| `logprobs` | `integer` | `15`, `61` | Requested top-$N$ candidate log-probabilities per step. |
| `top_p` | `float` | `0.46`, `1` | Nucleus probability threshold in $(0, 1]$. |
| `top_k` | `integer` | `71`, `88`, `430` | Hard candidate rank cutoff. |
| `min_p` | `float` | `0.18`, `0.51` | Relative minimum probability floor vs. top-1 token. |
| `presence_penalty` | `float` | `0.32` | Constant penalty applied to previously seen tokens. |
| `frequency_penalty` | `float` | `0`, `0.21` | Count-scaled penalty applied to repeated tokens. |
| `repetition_penalty` | `float` | `1`, `1.37` | Multiplicative logit penalty (`1.0` = disabled). |
| `seed` | `integer` | `86` distinct values | Per-generation RNG seed for reproducibility. |
| `blue_noise` | `boolean` | `false` | Optional blue-noise sampling toggle (inactive here). |
| `stop` | `null \| string[]` | `null` | No explicit stop sequence configured. |

---

## 5. Directory Topology & Experimental Roadmap

### 5.1 Repository Topology

```text
stochastic-semiotics/
├── README.md                                                  # Foundational technical specification (this document)
├── The Semiotic Noise Floor - ACS Infra Research Report.pdf   # Accompanying ACS Infra research report (118 KB)
├── docs/
│   └── analysis-report.md                                     # Quantitative report with Mermaid charts & state diagrams
├── scripts/
│   └── analyze_corpus.py                                      # Zero-dependency Python script reproducing corpus metrics
├── playground-2.json                                          # Loom v2 branching DAG export with token logprobs (19 MB, 92 nodes)
└── playground.jsonl                                           # Flat JSONL trace of 86 generation records (191 KB)
```

### 5.2 Visual Status Telemetry & Reports

For full empirical histograms, depth × status cross-tabs, and generation lifecycle diagrams, see [`docs/analysis-report.md`](docs/analysis-report.md) (reproducible via `python3 scripts/analyze_corpus.py`).

```mermaid
pie showData
    title Loom v2 Node Status (playground-2.json, n=92)
    "completed" : 44
    "cancelled" : 38
    "null (uninitialized)" : 10
```

### 5.2 Phased Research Roadmap

- **Phase 1 — Current Implementation (Artifact Capture):**
  - Preserved dual-format generation corpus (`playground-2.json` Loom v2 tree + `playground.jsonl` flat trace).
  - Captured `15,638` token-level logprob entries across `39` nodes under extreme temperatures (`T ∈ {19.4, 28.0}`).
  - Archived companion report `The Semiotic Noise Floor - ACS Infra Research Report.pdf`.

- **Phase 2 — Active Exploration (Reproducible Analysis Tooling):**
  - Add a lightweight Python analysis script (`scripts/analyze_logprobs.py`) to compute Shannon entropy $H(t)$, surprisal trajectories, and Unicode script-transition matrices from `playground-2.json`.
  - Add a schema validator ensuring `parent_id` referential integrity and `status` / `logprobs` consistency across exports.
  - Extract and index text summaries from the ACS Infra Research Report PDF into version-controlled Markdown.

- **Phase 3 — Open Questions:**
  - How do `min_p` and `top_k` thresholds interact with extreme temperatures ($T > 15$) to define the phase transition between structured multi-script imitation and pure uniform noise?
  - Does enabling `blue_noise: true` measurably reduce combining-diacritic runaway or modal collapse relative to standard i.i.d. categorical sampling?
  - How consistent is the semiotic noise floor across tokenizer families (`Trinity-Large-TrueBase` vs. `Llama-3.1-8B`) when subjected to identical high-entropy Unicode seed prompts?
