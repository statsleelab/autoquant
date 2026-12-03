# AutoQuant

Can Pi AutoResearch find a good mixed-precision model with ten evaluations? We measured every feasible layout in a 90-candidate search space for Qwen2.5-1.5B on an Apple M4. The best layout used 17.1% fewer weight bytes than uniform 8-bit and increased held-out perplexity by 0.70% relative to BF16. Across 20 paired starts, sequential Pi reached mean development rank 30.35. Random search reached 7.50.

- [Read the research report](https://statsleelab.github.io/autoquant/)
- [Inspect the protocol and search records](studies/closed-world-01/)
- [Replay and audit the experiment](studies/closed-world-01/REPLAY.md)
- [Download the MLX checkpoints](https://github.com/statsleelab/autoquant/releases/tag/research-v1)

The experiment estimates search efficiency for one fixed model, proposer, budget, and corpus. The repository includes the earlier pilot, sensitivity screen, independent confirmation, and a post hoc test of candidate presentation order.

## Reproduce the baseline

The original machine was an Apple M4 with 16 GiB unified memory, macOS 15.1, and Python 3.12.13. Run the following from the repository root on Apple Silicon.

```sh
./setup.sh
.venv/bin/python benchmark.py
```

Setup creates the Python 3.12 environment, checks a small greedy-generation example, and downloads the pinned model and validation data. The initial download includes about 3.1 GB of model weights. Subsequent baseline measurements use the local cache. The benchmark warms up once and times three 64-token greedy generations with fresh KV caches. It measures first-token latency from tokenized input and decode throughput over the remaining 63 tokens. It computes token-weighted perplexity on the first 32 eligible validation passages, using up to 128 tokens per passage. Each process records generation and full-evaluation MLX memory peaks separately from peak RSS.

## Research archive

| Study | Question | Records |
|---|---|---|
| Initial pilot | Can five mixed layouts clear the baseline gates? | [Methods](RESEARCH.md) · [Results](studies/pilot-a5a9c3fc/report.md) |
| Sensitivity screen | Can individual region measurements guide mixed precision? | [Methods](ROUND2.md) · [Results](studies/sensitivity-01/report.md) |
| Confirmation | Does the earlier mixed model retain quality on fresh articles and science questions? | [Results and reproduction](studies/confirmation-01/report.md) |
| Blind search | Does sequential feedback improve search under an equal budget? | [Primary study](studies/closed-world-01/report.md) · [Order diagnostic](studies/closed-world-01/order-check/report.md) |

The results directory contains individual MLX benchmark records. Archived script fingerprints identify the original measurement code. Publication changes include English report text and portable paths. Per-user credentials, dependency caches, local server logs, and transient Git worktrees are excluded. [Source attribution](ATTRIBUTION.md)
