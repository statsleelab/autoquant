# AutoQuant

Can Pi AutoResearch find a good mixed-precision model with ten evaluations? We measured every feasible layout in a 90-candidate search space for Qwen2.5-1.5B on an Apple M4. The best layout used 17.1% fewer weight bytes than uniform 8-bit and increased held-out perplexity by 0.70% relative to BF16. Across 20 paired starts, sequential Pi reached mean development rank 30.35. Random search reached 7.50.

- [Read the research report](https://statsleelab.github.io/autoquant/)
- [Inspect the protocol and search records](studies/closed-world-01/)
- [Replay and audit the experiment](studies/closed-world-01/REPLAY.md)
- [Download the MLX checkpoints](https://github.com/statsleelab/autoquant/releases/tag/research-v1)

The experiment estimates search efficiency for one fixed model, proposer, budget, and corpus. The repository includes the earlier pilot, sensitivity screen, independent confirmation, and a post hoc test of candidate presentation order.
