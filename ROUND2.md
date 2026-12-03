# Sensitivity-guided mixed precision

We varied the precision of seven four-block groups and the tied input/output embedding independently. The evaluator inspected MLX packing for 197 eligible modules. GPU trials ran serially.

## Reproduction

Prepare Python and Pi as described in the [pilot guide](RESEARCH.md) and start its dedicated local Ollama endpoint with qwen3.5:9b. Use a fresh study name.

```sh
export AUTOQUANT_STUDY=sensitivity-repeat-01
.venv/bin/python sensitivity.py screen
.venv/bin/python sensitivity.py greedy
node pi-runtime/pilot.mjs --sensitivity
.venv/bin/python sensitivity_final.py
```

Both methods started with the uniform 8-bit reference and eight single-region probes. The rule accumulated regions in order of increasing development loss and measured five combinations. Pi saw passage losses, memory, speed, its own history, and an additive estimate based on single-region loss changes. The records preserve the proposer's predictions and rationales alongside measured results. Pi handled evaluation, acceptance, and restoration.

Each method selected its lowest-memory eligible layout from shared observations and its five additional trials, breaking development ties by perplexity. After freezing both choices, we used the first 32 eligible test passages starting at original row 2000 and checked for overlap with previous samples. Each fresh process generated 64 tokens three times after warm-up. We used two processes per layout and input length. The final command can resume an interrupted evaluation. [Held-out results](studies/sensitivity-01/report.md)
