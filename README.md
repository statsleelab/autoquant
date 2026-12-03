# AutoQuant — Mixed-Precision Search on Apple Silicon

[![Measured layouts](https://img.shields.io/badge/Layouts_measured-90%2F90-21624b?style=for-the-badge)](studies/closed-world-01/candidates.csv)
[![Paired starts](https://img.shields.io/badge/Paired_starts-20-284869?style=for-the-badge)](studies/closed-world-01/repetitions.csv)
[![GitHub Pages](https://img.shields.io/badge/GitHub_Pages-Interactive_report-515d87?style=for-the-badge)](https://statsleelab.github.io/autoquant/)

> **[Read the interactive research report →](https://statsleelab.github.io/autoquant/)**
>
> Compare all four methods at any query budget from one to ten. [Measured layouts](studies/closed-world-01/candidates.csv) · [Frozen protocol](studies/closed-world-01/protocol.json) · [MLX checkpoints](https://github.com/statsleelab/autoquant/releases/tag/research-v1)

## 1. Overview

Can Pi AutoResearch find a near-optimal quantized model in ten evaluations? We exhaustively measured 90 equal-size layouts for Qwen2.5-1.5B on an Apple M4. A local Qwen3.5-9B proposer then searched with access to the scores of only the layouts it queried. Measuring every candidate let us compare each search result with the actual optimum.

- **Model quality.** Layout `848466` used 17.1% fewer weight bytes than uniform 8-bit. Its held-out perplexity (PPL) was 15.7250 versus 15.6154 for BF16, a 0.70% increase.
- **Search quality.** Across 20 paired starts, random search achieved the lowest mean best rank (7.50). The sensitivity rule reached the top ten on every start. Sequential Pi averaged rank 30.35 and missed the predeclared advantage threshold against all three controls.
- **Presentation order.** Shuffling the candidate menu improved sequential Pi’s mean rank from 38.88 to 13.12 on the same eight starts. This follow-up was exploratory. [Order diagnostic](studies/closed-world-01/order-check/report.md)

## 2. Experiment summary

| Study | Question | Measured outcome |
|---|---|---|
| [Five-proposal pilot](studies/pilot-a5a9c3fc/report.md) | Could Pi find a mixed layout within the quality gate? | All five missed the development gate. Uniform 8-bit nearly matched held-out BF16 PPL. |
| [Sensitivity screen](studies/sensitivity-01/report.md) | Did eight single-region probes guide better choices? | The rule-selected layout raised held-out PPL by 4.77% versus BF16. Pi’s selection raised it by 8.43%. |
| [Independent confirmation](studies/confirmation-01/report.md) | Did the mixed layout meet the deployment criteria on fresh data? | The earlier 20-block layout’s one-sided 95% upper bound reached +5.20% PPL, above the 5% limit. The confirmation selected uniform 8-bit. |
| [Blind 90-layout search](studies/closed-world-01/report.md) | Did sequential feedback improve search under an equal budget? | Batch and sequential Pi tied on 16 of 20 starts. Random search found the optimum on four starts. |

### Primary comparison after ten evaluations

| Search method | Mean best rank ↓ | Mean regret ↓ (nats/token) | Top 10 | Mean held-out winner PPL ↓ |
|---|---:|---:|---:|---:|
| Random | 7.50 | 0.005273 | 15/20 | 15.8182 |
| Sensitivity rule | 9.40 | 0.008615 | 20/20 | 15.8355 |
| Batch Pi | 30.85 | 0.016419 | 3/20 | 16.0025 |
| Sequential Pi | 30.35 | 0.016088 | 4/20 | 15.9986 |

Each method spent two of its ten queries on the same starting layouts within a run. Regret is the difference between the lowest feasible development loss found and the lowest loss measured across the 90 candidates. Test passages were scored after selection. [Per-run results](studies/closed-world-01/repetitions.csv) · [Search efficiency by query](https://statsleelab.github.io/autoquant/#efficiency)

## 3. Quick start

To explore the results without installing the MLX runtime, open the [interactive report](https://statsleelab.github.io/autoquant/). To reproduce the baseline on Apple Silicon with Python 3.12, run the following commands.

```sh
git clone https://github.com/statsleelab/autoquant.git
cd autoquant
./setup.sh
.venv/bin/python benchmark.py
```

Setup installs pinned dependencies, checks greedy generation, and downloads the pinned base model (about 3.1 GB of weights) and validation data. The original machine was an Apple M4 with 16 GiB unified memory, macOS 15.1, and Python 3.12.13. The baseline warms up once, then times three 64-token generations with fresh caches. It reports token-weighted PPL on 32 validation passages and records generation peak, full-evaluation peak, and process RSS separately.

To regenerate the primary and menu-order summaries from the archived measurements, run these commands in order.

```sh
.venv/bin/python closed_world_results.py summarize
.venv/bin/python closed_world_order.py
```

For a full search replay, the guide covers the pinned Pi runtime, Ollama proposer, and MLX component checkpoints. [Replay and audit guide](studies/closed-world-01/REPLAY.md)

## 4. Repository structure

```text
docs/                      GitHub Pages report and search-efficiency figure
pi-runtime/                Pi AutoResearch integration and locked dependencies
results/                   Individual MLX benchmark records
studies/
  pilot-a5a9c3fc/          Pilot proposals, decisions, and held-out results
  sensitivity-01/          Eight shared probes and both search histories
  confirmation-01/         Independent test and deployment decision
  closed-world-01/         Protocol, all 90 scores, search traces, and order check
benchmark.py               Baseline timing, memory, and perplexity measurements
closed_world_replay.sh     Replay entry point for the primary study and order check
```

[Initial pilot methods](RESEARCH.md) · [Sensitivity methods](ROUND2.md) · [Model and data attribution](ATTRIBUTION.md) · [Checkpoint release and checksums](https://github.com/statsleelab/autoquant/releases/tag/research-v1)

## Contributors

[@dleelab](https://github.com/dleelab)
