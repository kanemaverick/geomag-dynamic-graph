# AutoResearch Classic (`--no-fork`) Evaluation Summary

- **Session**: `loop-261223-0054`
- **Protocol**: `autoresearch` classic `--no-fork`, strict atomic git commits + `git revert HEAD --no-edit` on discard
- **Validation Dataset**: Original `hourly.npz` (Train: 2012–2021 `N=87,610`, Val: 2022 `N=8,698`, 68 stations; Test 2023–2024 untouched)
- **Metric**: Validation 3-horizon arithmetic mean RMSE `(RMSE_1h + RMSE_2h + RMSE_3h) / 3` (lower is better)
- **Guard**: Zero future leakage, split isolation (60h), finite predictions, identical samples, exact matched GNN parameter counts, `P A P^T` spectral invariance, non-degenerate graph sensitivity — **PASS on all 7 runs (0 + 6)**

## Iteration Ledger

| Iter | Commit | Val 3h-Mean RMSE (nT) | Delta vs Incumbent | Guard | Status | Change |
|---:|---|---:|---:|---|---|---|
| 0 | `b43b747` | 5.008139 | 0.000000 | PASS | baseline | Initial StationGNN (12 ΔH, overlap≥10, r≥0.7, GRU, 2-layer interaction MP, MSE) |
| 1 | `69bbc9e` | 4.996883 | -0.011256 | PASS | **keep** | Horizon-balanced RMSE loss (`loss_type: mse -> rmse`) |
| 2 | `f06978b` | **4.954777** | **-0.042106** | PASS | **keep** | Joint regularization + LR update (`dropout 0.25`, `wd 1e-3`, `lr 8e-4`, `patience 9`; noted as multi-param optimization bundle, not single-factor) |
| 3 | `a062590` | 4.961147 | +0.006370 | PASS | discard | Sigmoid message gate + off-diagonal connectivity scalar (+18.8k params; reverted) |
| 4 | `78ef7b3` | 4.962459 | +0.007682 | PASS | discard | Causal 2-layer 1D TCN replacing per-station GRU (reverted) |
| 5 | `d2c1587` | 4.963978 | +0.009201 | PASS | discard | Lower graph self-loop weight `1.0 -> 0.25` (reverted) |
| 6 | `0e57781` | 4.996640 | +0.041863 | PASS | discard | Reduce `hidden_dim 48 -> 32` (reverted) |

## Summary Statistics

- **Total iterations**: 6 (plus Iteration 0 baseline)
- **Kept / Discarded**: 2 kept / 4 discarded (all 4 negative results preserved in TSV and git revert history)
- **Best Val 3h-Mean RMSE**: `5.008139 -> 4.954777 nT` (`-0.053362 nT`, `-1.07%`)
- **Frozen Design**: Incumbent state equivalent to commit `f06978b` (`91,387` params across all 4 controlled GNN variants; `loss_type="rmse"`, `dropout=0.25`, `weight_decay=1e-3`, `lr=8e-4`, `hidden_dim=48`, `temporal_encoder="gru"`, `num_gnn_layers=2`, `graph_self_loop=1.0`, aligned `12 ΔH, overlap≥10, r≥0.7` positive-weight graph).
