# Case-Driven Post-Hoc Diagnostic: Station Influence, High-Latitude Concentration, Opposite-Polarity Edges, and LRV Audit

> **Status & Scientific Framing**: This is a **case-driven post-hoc sensitivity diagnostic** motivated by the observation that in the May 10, 2024 pre-crossing snapshot (`S2`, `2024-05-10 18:00 UTC end`), all 19 positive cross-latitude edges ($r \ge +0.7$, $|\mathrm{MLAT}| \ge 60^\circ \leftrightarrow <40^\circ$) connect to station `LRV` (Leirvogur, Iceland; $\mathrm{MLAT} = 68.89^\circ$). Primary analyses (`results/` and parent `evidence/physics/`) remain strictly frozen and unchanged. All findings on `LRV` are strictly descriptive data-quality and neighbor-consistency diagnostics—**no instrument-anomaly verdict or causal attribution is made**.

## 1. Exact 68-Station Leave-One-Station-Out (LOSO) Influence (`loso_station_influence.csv`, `loso_summary.csv`)

- **Frozen Inputs**: Official `../data/hourly_qc.npz` (`sha256=38f557e8b96798c6...`) and the exact frozen 49 non-overlapping `Dst <= -50 nT` events, 49 matched quiet controls, and 49 matched at-risk controls from `results/`.
- **Exact Method**: For each unique evaluation hour $t$ across `far_pre = [-24, -15]` h and `pre = [-3, -1]` h (1,911 hours), we retain the original $r \ge 0.7$ adjacency and valid-pair masks and remove station $k \in \{1, \dots, 68\}$ individually (bit-for-bit identical to excluding station $k$ prior to pairwise correlation).
- **Outputs**:
  - Per-station original active rate across evaluation hours (`active_rate_all_eval_hours`, `active_rate_storm_pre3`, `active_rate_storm_far`, `active_rate_quiet_pre3`).
  - Recomputed event-level DiD ($\text{Pre}[-3,-1] - \text{Far}[-24,-15]$, Storm − Quiet and Storm − At-Risk) and pre-level shifts for total edge density $\rho$ and cross-latitude normalized density $\rho_{\text{HL}}$, with 95% event-level bootstrap CIs, sign-permutation p-values, shift relative to the 68-station estimate, and maximum single-event impact.
  - Summary influence range (`[loso_min, loso_max]`) and most influential station per metric (`loso_summary.csv`).

## 2. Per-Event Pre-Crossing (`[-3, -1]` h) High-Latitude Single-Station Concentration (`pre3_highlat_concentration_*.csv`)

- Because every cross-latitude edge $\{h, l\}$ has exactly one high-latitude endpoint $h$ ($|\mathrm{MLAT}| \ge 60^\circ$), the single-station concentration share is $\max_h d_{\text{HL}}(h) / m_{\text{HL}} \in [1/N_{\text{high}}, 1]$.
- **Zero-Edge Separation**: Windows with $m_{\text{HL}} = 0$ are explicitly separated (`has_hl_edges = False`, `max_high_share = NaN`, `top_high_code = ""`), never pooled with edge-bearing windows.
- Computed for both **3-hour pooled event windows** (49 storms vs 49 matched quiet controls) and **individual pre-crossing hours** (147 storm hours vs 147 quiet hours), reporting the median/IQR of `max_high_share` given edges, exact count/fraction where 100% of cross-latitude edges concentrate on one high-latitude station, `LRV` share/top frequency, and active high-latitude station counts.

## 3. S1–S4 Drop-LRV, Leave-One-Peak-Hour-Out, and Opposite-Polarity Audit (`s1_s4_lrv_l1o_polarity.csv`, `s2_final_hour_dh_sign_summary.csv`)

- For all four May 2024 snapshots (`S1–S4`), compares:
  1. `original_12h_raw` ($12\text{h}, \ge 10$ common, $r \ge +0.7$)
  2. `drop_LRV_12h_raw`
  3. `l1o_11h_min9_raw` (removing the single peak `median(|ΔH|)` hour on the common time axis, $11\text{h}, \ge 9$ common)
  4. `l1o_plus_drop_LRV_11h_raw`
  5. `original_12h_cmr_mean` and `drop_LRV_12h_cmr_mean`
- **Opposite-Polarity Check** (preserving positive $r \ge +0.7$ unchanged): For each frame and variant, additionally tabulates negative-correlation counts/densities ($r \le -0.7$) and absolute-correlation counts/densities ($|r| \ge 0.7$) across all valid pairs and across High–Low pairs, plus the band-stratified sign distribution of final-hour $\Delta H$ at `S2` (`2024-05-10 17:00 UTC start / 18:00 UTC end`).

## 4. Neutral LRV Quality & Neighbor Consistency (`lrv_quality_and_neighbors.csv`)

- Reports 3-component coverage across 2012–2021, 2022, and 2023–2024, 2023–2024 $\Delta H$ dispersion/quantiles, pairwise $\Delta H$ correlation with `LRV`, and mean correlation to low-latitude stations for `LRV`, its 8 nearest observatories, and all 15 high-latitude stations. No anomaly label or causal claim is inferred.

## 5. Independent Verification and Per-Pair Deletion (`verify_checks.csv`, `pair_station_deletion.csv`, `s2_station_deletion.csv`, `s2_lrv_edge_list.csv`, `lrv_pair_deletion_summary.csv`)

`scripts/verify_station_influence.py` (read-only on frozen `results/`; all 8 checks PASS):
- Cached `r>=0.7` adjacency/valid-pair counts equal frozen `hourly_topology_2020_2024.csv.gz` on all 1,911 evaluation hours (0 mismatches).
- Fast leave-one-station-out subtraction equals literal column deletion + full recomputation (S2: all 68 stations; plus 25 random evaluation hours; 291 comparisons, 0 mismatches).
- S1-S4 original counts equal frozen `snapshot_summary.csv` (total/cross-lat: S1 66/12, S2 417/19, S3 218/10, S4 133/19); in frozen `snapshot_edges.csv` all 19 S2 cross-latitude edges are incident to LRV. Deleting any single non-LRV station removes at most 1 of them; deleting LRV leaves 0.
- Per-pair table (49 pairs x {quiet, at-risk} x 68 stations) re-derives the DiD independently; its means equal `loso_station_influence.csv` to 1e-16. LRV deletion: pair-level cross-lat DiD sign flips in 5/49 (quiet) and 3/49 (at-risk) pairs, max |change| 0.059/0.065 (event 37); other stations reach comparable single-pair changes (0.053 FCC, 0.066 MAW).
- Files in `results/` are byte-identical before/after (29 hashed).

Scope note: post-hoc, case-driven; S2 is a single 12 h window ending 2024-05-10 18:00 UTC (hour stamp 17:00). Nothing here re-tunes thresholds, windows, or matching, and no instrument-fault or causal statement is made about LRV.

## Reproducibility

Run from `study/physics/`:
```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run pytest tests/test_station_influence.py -v
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python scripts/run_station_influence.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python scripts/verify_station_influence.py
```
