# Mixed-precision confirmation

The frozen decision rules selected **q8** for deployment. The exported MLX checkpoint reproduced all module bit widths and the 64 generated token IDs after reload.

## Held-out evaluation

We evaluated 256 passages from 56 previously unused WikiText-2 articles and scored 29,763 next tokens. Parentheses give article-paired bootstrap 95% intervals for the relative change in perplexity from BF16. Memory is peak active MLX allocation during generation.

| Role | Layout | PPL change % (95% interval) | One-sided 95% upper % | ARC correct / 256 | 16-token GiB / tokens/s | 2048-token GiB / tokens/s | Point gates |
|---|---|---:|---:|---:|---:|---:|---|
| BF16 | bf16 | +0.00 (+0.00, +0.00) | +0.00 | 203 | 2.892 / 30.8 | 3.383 / 29.8 | Pass |
| Uniform 8 | q8 | +0.21 (+0.10, +0.33) | +0.31 | 203 | 1.568 / 58.1 | 2.122 / 53.7 | Pass |
| Uniform 4 | q4 | +20.79 (+19.47, +22.21) | +21.96 | 184 | 0.851 / 100.8 | 1.512 / 90.5 | Fail |
| Prior winner | b22 | +4.72 (+4.14, +5.30) | +5.20 | 193 | 1.136 / 78.7 | 1.789 / 72.1 | Pass |
| Fixed | b23 | +5.62 (+5.00, +6.26) | +6.16 | 194 | 1.093 / 82.5 | 1.749 / 74.3 | Fail |
| Adaptive | b23 | +5.62 (+5.00, +6.26) | +6.16 | 194 | 1.093 / 82.5 | 1.749 / 74.3 | Fail |

## Development search

Layout bLR uses 4-bit blocks 8–19 plus L adjacent block pairs to the left and R pairs to the right. All remaining blocks and the tied embedding use 8 bits with group size 64. The previous winner was b22.

| Method | Trial | Layout | Development PPL | Peak generation GiB |
|---|---:|---|---:|---:|
| fixed | 1 | b21 | 18.605 | 1.175 |
| fixed | 2 | b32 | 19.350 | 1.088 |
| fixed | 3 | b23 | 18.829 | 1.088 |
| fixed | 4 | b33 | 19.468 | 1.044 |
| fixed | 5 | b43 | 19.563 | 1.000 |
| adaptive | 1 | b32 | 19.350 | 1.088 |
| adaptive | 2 | b23 | 18.829 | 1.088 |
| adaptive | 3 | b24 | 19.654 | 1.044 |
| adaptive | 4 | b12 | 18.619 | 1.175 |
| adaptive | 5 | b03 | 18.684 | 1.175 |

Both methods received four common references and five additional trials. Duplicate layouts reused the same measurement. Development results fixed the winners. The adaptive rule updated a linear estimate from measured boundaries and log perplexity. This confirmation used an algorithmic proposer.

## Reproduction and interpretation

Run these commands from the project root.

```sh
.venv/bin/python confirmation.py study
.venv/bin/python confirmation_report.py
```

See protocol.json for frozen rules, frozen.json for both histories, runs/ for measurements, summary.json for device and interval data, and checkpoint-manifest.json for exported file sizes and hashes.

The 2048-token speed probe concatenated actual development passages. Perplexity scoring used up to 128 tokens per passage. The zero-shot science evaluation scored answer letters on 256 fixed four-option ARC-Challenge test questions. The sample and scoring method limit the interpretation of small accuracy differences.

[Pinned ARC data](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453)
