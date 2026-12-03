# Qwen2.5-1.5B on Apple M4

Pi AutoResearch pilot with five proposals from local Qwen3.5-9B. Every MLX measurement used its own process after unloading the proposer.

## Development search

| Layout (8-bit block IDs for mixed) | Pi decision | PPL | GiB | tok/s |
|---|---|---:|---:|---:|
| q8 | keep | 12.0473 | 1.888 | 57.07 |
| mixed:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 | checks_failed | 13.3934 | 1.681 | 64.35 |
| mixed:25,26,27 | checks_failed | 13.9038 | 1.223 | 89.65 |
| mixed:1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 | checks_failed | 13.4621 | 1.659 | 64.84 |
| mixed:10,11,12,13,14,15,16,17,18,19,20,21,22,23 | checks_failed | 13.8259 | 1.463 | 75.43 |
| mixed:0,1,2,3,4,5,6,7,8,9 | checks_failed | 13.6680 | 1.376 | 72.21 |

Development gates: PPL ≤ 12.6509, speed ≥ 27.47 tok/s.

## Held-out comparison

WikiText-2 raw test, first 32 eligible passages, 3503 predictions. PPL ceiling 18.9342; throughput floor 27.50 tok/s. Each pair shows two independent launches.

| Layout | PPL | Peak MLX GiB | Decode tok/s | TTFT ms | Pass |
|---|---:|---|---|---|---|
| BF16 | 18.0326 | 3.10 / 3.10 | 29.92 / 31.19 | 103.39 / 100.72 | True |
| Uniform 8-bit | 18.0728 | 1.89 / 1.89 | 57.68 / 58.18 | 57.06 / 55.79 | True |
| Uniform 4-bit | 21.5348 | 1.16 / 1.16 | 102.34 / 101.99 | 38.79 / 38.55 | False |
| Frozen mixed | 20.4590 | 1.68 / 1.68 | 65.05 / 66.83 | 51.43 / 50.76 | False |
| Matched control | 19.9047 | 1.68 / 1.68 | 66.60 / 66.69 | 51.26 / 51.06 | False |

Device memory win against eligible uniform baselines: False.
Frozen candidate minus matched-control perplexity: +0.5544.

The final sample was reserved until the selection was frozen. A single 32-passage sample and generation prompt limit generalization.

Per-run JSON under the project results directory contains the actual reloaded bit map, passage losses, token IDs, peak memory, and software versions. The .auto directory in this study contains the frozen decision, trial history, protocol, and Pi event log.
