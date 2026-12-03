# M4 quantization pilot

The model being measured is the pinned Qwen2.5-1.5B checkpoint from Phase 1. Qwen3.5-9B is a separate, locally hosted proposal model. Its input is limited to the experiment protocol, development measurements, and previously tested layouts. The driver validates its structured output and gives Pi AutoResearch the proposed change. The proposal model is unloaded before each MLX benchmark.

## Reproduce the development measurements

After running the setup instructions in README.md, use one fresh Python process per layout.

```sh
.venv/bin/python quant_trial.py bf16 --label phase2-3
.venv/bin/python quant_trial.py q8 --label phase2-3
.venv/bin/python quant_trial.py q4 --label phase2-3
.venv/bin/python quant_trial.py mixed:3,10,17,24 --label phase2-3
```

Each experiment converts from the pinned source in a child process, reloads the checkpoint, and verifies the packed width, group size, mode, and actual bit depth of every eligible projection and the tied embedding. Mixed layouts use 4-bit tied embeddings and 8-bit weights for all seven projections of each listed zero-based block. The other blocks use 4-bit weights. Temporary checkpoint directories are released after measurement. Full records accumulate under results/.

## Reproduce the five-proposal pilot

Use Node 24, npm and Ollama with the local qwen3.5:9b model. Install the locked Pi dependencies with `npm ci --prefix pi-runtime --ignore-scripts`. Start the dedicated local proposal endpoint in a separate terminal.

```sh
OLLAMA_HOST=127.0.0.1:11583 OLLAMA_KEEP_ALIVE=0 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 ollama serve
```

Run `node pi-runtime/pilot.mjs`. The driver creates a fresh Git repository under studies/ with only the layer assignment tracked. It initializes the official Pi AutoResearch experiment tools, measures the 8-bit baseline and evaluates five unique proposals. Pi applies the quality and speed checks, keeps eligible nondominated memory–perplexity configurations, and restores the tracked layout after a discarded trial. The driver writes the study directory to the console and records proposals, choices, thresholds, model digest, and the frozen candidate in its .auto directory. Fixed seeds encourage repeatability; timing and local proposal choices can vary.

Run `.venv/bin/python final_eval.py studies/<pilot-directory>` after the search finishes. The evaluator requires the frozen selection before opening the test split. It measures each unique layout twice, reversing the order on the second pass. It writes report.md and heldout.json alongside the isolated Git repository. A rerun after an interruption reuses successful held-out records associated with that study and repetition.

The development screen uses the recorded first Phase 1 BF16 run as its reference. The final comparison computes the same relative limits from fresh held-out BF16 measurements. For a memory win, the selected mixed candidate must satisfy the gates on both splits and its larger held-out memory peak must be below both measurements of the lowest-memory eligible uniform baseline. When no development candidate qualifies, the best-perplexity mixed candidate is reported as exploratory.
