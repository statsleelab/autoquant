# Replaying the 90-layout experiment

Each digit sets the precision of four ordered transformer blocks. The final four blocks and shared embedding stay at 8 bits. The optimum is specific to the measured model, corpus, and feasibility rule in [the protocol](protocol.json).

To regenerate the English summaries from the saved records without running inference, use the project Python to run `closed_world_results.py summarize` followed by `closed_world_order.py`.

For a full replay from the repository root, run the Python setup, install the locked Pi runtime, and make the local Qwen3.5-9B proposer available to Ollama. The replay uses Node 24, R, and an Apple Silicon MLX runtime.

```sh
./setup.sh
npm ci --prefix pi-runtime --ignore-scripts
ollama pull qwen3.5:9b
./closed_world_replay.sh
./closed_world_replay.sh order-check
```

A replay reuses completed trials and frozen proposals. It verifies the sealed oracle before reuse. For a fresh search and independent measurements, use a separate checkout and an empty studies/closed-world-01 directory. Keep earlier studies as inputs for sensitivity priors and corpus overlap checks.

- **Measurements.** components.json records tensor payload sizes and reload checks. The oracle directory stores passage-level losses, decode rates, and first-token latency for all 90 layouts and both references. direct-check.json records the independent conversion check for one mixed layout.
- **Blinding.** public.json contains candidate layouts, earlier group sensitivities, and common starts. Only the evaluator reads the private score table during a trial. The local proposer receives a text payload. Saved requests and raw answers are under search/. Batch formatting retries spend no additional score queries. The published oracle is available for independent auditing.
- **Analysis.** frozen.json and repetitions.csv record all 20 paired starts. curves.csv and efficiency.png show best-so-far performance. All distinct selected layouts received held-out PPL evaluation. The designated representatives received ARC scores. The separate eight-start diagnostic changes menu order and is documented in [the order report](order-check/report.md).
- **Weights.** Each downloadable tar contains a complete MLX model under a single top-level directory. Extract the 4-, 6-, and 8-bit component archives into studies/closed-world-01/components/4, /6, and /8 respectively, stripping the first directory with tar --strip-components 1. Extract the confirmation archive the same way into studies/confirmation-01/checkpoint. The evaluator can also regenerate the components from the pinned base. [Checkpoint release](https://github.com/statsleelab/autoquant/releases/tag/research-v1)
