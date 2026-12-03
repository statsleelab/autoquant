# M4 Qwen2.5-1.5B sensitivity-guided quantization

Each probe lowered one region of the 8-bit model to 4 bits. Both methods saw the same eight probes and evaluated five additional combinations.

**Sensitivity rule** selected a layout that passed the joint held-out gates across both input lengths. Short-input peak memory fell 23.1% versus uniform 8-bit. Held-out PPL changed +4.77% versus BF16.

**Pi agent** selected a layout that failed the joint held-out gates across both input lengths. Short-input peak memory fell 13.8% versus uniform 8-bit. Held-out PPL changed +8.43% versus BF16.

## Single-region sensitivity

| Region at 4 bits | Development PPL | MiB saved vs 8-bit | Decode tokens/s |
|---|---:|---:|---:|
| Blocks 0–3 | 12.4689 | 89.2 | 60.6 |
| Blocks 4–7 | 12.1595 | 89.2 | 57.3 |
| Blocks 8–11 | 12.1185 | 89.2 | 60.5 |
| Blocks 12–15 | 12.0846 | 89.2 | 59.2 |
| Blocks 16–19 | 12.0839 | 89.2 | 61.2 |
| Blocks 20–23 | 12.2346 | 89.2 | 61.6 |
| Blocks 24–27 | 12.5258 | 89.2 | 61.6 |
| Tied embedding | 12.8713 | 123.2 | 63.1 |

## Equal-budget search

Groups 0–6 each contain four consecutive blocks. Group 7 is the tied embedding. Listed groups use 4 bits and the remaining groups use 8 bits.

| Trial | Method | 4-bit groups | Development PPL | Peak MLX GiB | Passed |
|---:|---|---|---:|---:|---|
| 1 | rule | 3,4 | 12.1266 | 1.714 | Pass |
| 1 | agent | 0,1 | 12.6022 | 1.714 | Pass |
| 2 | rule | 2,3,4 | 12.1730 | 1.627 | Pass |
| 2 | agent | 0,1,2 | 12.7281 | 1.627 | Fail |
| 3 | rule | 1,2,3,4 | 12.2603 | 1.540 | Pass |
| 3 | agent | 0,1,4 | 12.6339 | 1.627 | Pass |
| 4 | rule | 1,2,3,4,5 | 12.4504 | 1.453 | Pass |
| 4 | agent | 0,1,4,6 | 12.7922 | 1.540 | Fail |
| 5 | rule | 0,1,2,3,4,5 | 12.9343 | 1.365 | Fail |
| 5 | agent | 0,1,4,7 | 13.5242 | 1.507 | Fail |

## Held-out evaluation

After freezing both choices, we predicted 3825 tokens across 32 fresh WikiText-2 test passages disjoint from the earlier evaluation. We ran two independent processes per configuration for short and 512-token inputs, reversing the second run order. The long input repeats the prompt tokens.

| Input | Role | Layout | PPL | Peak MLX GiB | Decode tokens/s | First token ms | Passed |
|---|---|---|---:|---:|---:|---:|---|
| short | bf16 | bf16 | 23.1737 | 3.095 | 29.9 | 102.3 | Pass |
| short | uniform8 | q8 | 23.1369 | 1.888 | 56.5 | 57.5 | Pass |
| short | uniform4 | q4 | 28.9667 | 1.158 | 98.8 | 39.5 | Fail |
| short | rule | low:1,2,3,4,5 | 24.2783 | 1.453 | 76.3 | 46.3 | Pass |
| short | agent | low:0,1,4 | 25.1268 | 1.627 | 68.1 | 49.5 | Fail |
| short | matched | low:1,3,5 | 23.8369 | 1.627 | 68.6 | 49.5 | Pass |
| 512 | bf16 | bf16 | 23.1737 | 3.123 | 29.7 | 469.4 | Pass |
| 512 | uniform8 | q8 | 23.1369 | 2.024 | 55.6 | 475.9 | Pass |
| 512 | uniform4 | q4 | 28.9667 | 1.367 | 97.4 | 457.3 | Fail |
| 512 | rule | low:1,2,3,4,5 | 24.2783 | 1.641 | 74.9 | 450.5 | Pass |
| 512 | agent | low:0,1,4 | 25.1268 | 1.784 | 68.2 | 450.6 | Fail |
| 512 | matched | low:1,3,5 | 23.8369 | 1.795 | 67.1 | 457.9 | Pass |

The PPL ceiling was 5% above matched BF16 and the speed floor was 90% of BF16 at each input length. Speed and latency are medians of process medians. Memory is the larger MLX peak. Identical layouts share measurements.

## Experiment records

See protocol.json for gates, screen.json for the probes, greedy.json and agent.json for search histories, frozen.json for selections, and heldout.json for repeat identifiers. Pi records and proposal inputs are in pi-a2209bc3/.auto/.
