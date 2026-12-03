# Candidate presentation order

This post hoc check followed a concentration of choices early in the menu. We reused the first eight paired starts, budget, model, temperature, and inference seeds. We applied the same shuffle to the menu and allowed-value schema. The primary analysis uses its original 20 starts.

| Method | Mean best rank | Mean regret | Top 10 / 8 | Additional choices from first ten positions |
|---|---:|---:|---:|---:|
| Random | 5.00 | 0.003994 | 8 | — |
| Sensitivity rule | 10.00 | 0.009096 | 8 | — |
| Sorted batch Pi | 40.12 | 0.021550 | 0 | 57/64 |
| Sorted sequential Pi | 38.88 | 0.020722 | 1 | 54/64 |
| Shuffled batch Pi | 13.38 | 0.008622 | 3 | 54/64 |
| Shuffled sequential Pi | 13.12 | 0.008519 | 3 | 47/64 |

Each Pi arm chose eight layouts after the two common observations. Sorted and shuffled conditions shared the oracle and inference seeds. Changing the input order could change model output.

The historical already_locked logging field captured the final list by reference. Inference requests had already been serialized. The audit reconstructed each locked prefix from the raw replies and independent available arrays and checked menu order, query order, budgets, and observations.
