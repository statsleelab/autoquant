# Blind search over 90 quantization layouts

Sequential Pi met the predeclared superiority criterion against all three controls in the 20-start study: **False**.

Each digit sets the bit width for four consecutive blocks from 0 to 23. The final four blocks and tied embedding use 8 bits. Every candidate contains 1,359,576,064 tensor bytes, excluding headers and tokenizer files. 90/90 passed the speed floor. Layout 848466 achieved the lowest development perplexity (16.90142).

| Method | Mean best rank | Mean regret (nats/token) | Rank 1 | Top 5 | Top 10 | Within 0.25% of optimal PPL | Mean held-out winner PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 7.50 | 0.005273 | 4/20 | 11/20 | 15/20 | 8/20 | 15.81820 |
| Sensitivity rule | 9.40 | 0.008615 | 0/20 | 2/20 | 20/20 | 0/20 | 15.83549 |
| Batch Pi | 30.85 | 0.016419 | 0/20 | 2/20 | 3/20 | 0/20 | 16.00251 |
| Sequential Pi | 30.35 | 0.016088 | 0/20 | 2/20 | 4/20 | 0/20 | 15.99856 |

Development PPL ranged from 16.9014 to 17.9550. The runner-up was 0.027% above the minimum. 3 layouts fell within the 0.25% tolerance. Ten random draws hit that set with probability 30.1%.

Both shared initial observations counted toward ten queries. With 90 feasible, uniquely ranked layouts, random sampling without replacement has expected best rank 8.27, an 11.1% probability of finding the optimum, and a 45.3% probability of reaching the top five. Regret is the best observed mean token NLL minus the minimum feasible mean token NLL.

## Contribution of sequential feedback

| Comparator | Mean regret difference (sequential minus comparator) | Simultaneous one-sided upper bound | Held-out PPL improvement | Wins / ties / losses |
|---|---:|---:|---:|---:|
| Random | +0.010815 | +0.015899 | -1.140% | 0/3/17 |
| Sensitivity rule | +0.007473 | +0.011763 | -1.030% | 1/3/16 |
| Batch Pi | -0.000331 | +0.004207 | +0.025% | 3/16/1 |

We bootstrapped 20,000 times over paired starts. Success required the multiplicity-adjusted upper bound for regret difference to fall below −log(1.0025) and mean held-out winner PPL to improve by at least 0.25% against each comparator. All repeats use one landscape.

## Held-out evaluation of frozen winners

We scored 128 fresh WikiText-2 test passages (15,156 next tokens). BF16 PPL was 15.6154 and uniform 8-bit PPL was 15.6327. We also scored the development winner and each method's most frequently selected layout on 128 fresh science questions. Lexicographic layout order broke frequency ties.

| Role | Layout | Development PPL | Held-out PPL | Held-out change vs BF16 | ARC correct / 128 |
|---|---|---:|---:|---:|---:|
| BF16 | bf16 | 16.8322 | 15.6154 | +0.00% | 100 |
| Uniform 8-bit | 888888 | 16.8485 | 15.6327 | +0.11% | 100 |
| Development winner | 848466 | 16.9014 | 15.7250 | +0.70% | 101 |
| Random representative | 848466 | 16.9014 | 15.7250 | +0.70% | 101 |
| Sensitivity rule representative | 884466 | 17.0559 | 15.8297 | +1.37% | 101 |
| Batch Pi representative | 648468 | 16.9830 | 15.8793 | +1.69% | 100 |
| Sequential Pi representative | 648468 | 16.9830 | 15.8793 | +1.69% | 100 |

## Reproduction and measurement cost

Pi AutoResearch experiment_init and experiment_run managed session logging and retention. Local Qwen3.5-9B proposed layouts. A separate runner handled score lookup and statistics. The proposer received text only. The search directory contains the proposals and observations.

Total measured GPU time for the 90 candidates was 13.8 minutes, excluding setup, baselines, and held-out evaluation. Batch Pi sessions took 4.1 minutes in total and sequential Pi sessions took 30.9 minutes.

The evaluator assembled each layout from separately saved and reloaded 4-, 6-, and 8-bit components. It checked bit widths and packing for 197 modules and counted safetensors payload bytes. The oracle process held multiple component models in memory, so its process peak does not measure a standalone layout's deployment footprint.

See protocol.json for the decision rules, sealed.json for oracle hashes, frozen.json for query sequences and selections, summary.json for statistics, and curves.csv for per-query performance.

## Post hoc menu-order diagnostic

Across the same eight starts, sequential Pi reached mean best rank 38.88 with a sorted menu and 13.12 with a shuffled menu. This post hoc comparison is reported separately. [Paired order diagnostic](order-check/report.md)
