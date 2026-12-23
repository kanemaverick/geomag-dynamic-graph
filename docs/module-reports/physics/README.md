> 交付版的文件位置和重建命令见 [受控复现实验清单](../audit/REPRODUCE.md)。请在新建工作区执行。

# Geomagnetic Observatory Correlation Network Physics Verification (`study/physics`)

Independent physical verification and publication-grade scientific visualization module for geomagnetic observatory correlation networks (completely independent of forecasting models).

## Official Input & Reproducibility

- **Official QC Dataset**: `../data/hourly_qc.npz` (`sha256=38f557e8b96798c68cb6e76bd4c40f37dd16cde8a8b5b44164f3eef08916c9df`, 113,976 UTC hours `2012-01-01T00` to `2024-12-31T23`, 68 observatories: 15 high-lat $|\text{MLAT}| \ge 60^\circ$, 21 mid-lat, 32 low-lat $|\text{MLAT}| < 40^\circ$).
- **Timestamp Convention**: Every hourly table explicitly includes both `time_start_utc` (`time[t]`, interval $[t, t+1\text{h})$) and `time_end_utc` (`time[t] + 1\text{h}`, causal publication time). Rolling 12-hour networks use 12 consecutive $\Delta H$ differences from 13 complete hourly $H = \sqrt{X^2+Y^2}$ samples ($\ge 10$ common valid pairs, non-zero variance, primary $r \ge 0.7$, sensitivity $r \ge 0.6, 0.8$).

Run from `study/physics/` (or from `evidence/physics/code/` after `uv sync`):

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run pytest -v
CODEX_MEMORY_CLASS=heavy OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python scripts/run_physics.py \
    --data ../data/hourly_qc.npz \
    --out results \
    --evidence ../../evidence/physics
```

## Key Empirical Findings (Independent 2023–2024 Test Period)

1. **Event Counts & Pre-Crossing Storm State**:
   - Primary ($\text{Dst} \le -50\ \text{nT}$, 24 h prior $> -50\ \text{nT}$): **50** crossings (**49** non-overlapping $\ge 48\ \text{h}$, 49/49 matched to quiet and primary at-risk controls). Before crossing, **46/50** (45/49 non-overlapping) already had $\text{Dst}(-1) \le -30\ \text{nT}$ and **45/50** (44/49) were already declining from $\tau=-3$ to $-1\ \text{h}$ (mean $\text{Dst}$ fell from $-4.5$ to $-29.0\ \text{nT}$; IMF $B_z = -7.1\ \text{nT}$).
   - Secondary ($\text{Dst} \le -100\ \text{nT}$): **17** crossings (all **17** non-overlapping, 17/17 matched).
2. **Pre-Crossing $[-3, -1]\ \text{h}$ vs Disjoint Far-Pre $[-24, -15]\ \text{h}$ (Storm vs Matched Quiet Controls)**:
   - Raw $r \ge 0.7$ edge density increases strongly ($\text{DiD} = +0.0531$, 95% CI $[+0.0288, +0.0799]$, sign-perm $p = 0.0001$), robust across $r \ge 0.6$ ($+0.0624, p=0.0005$), $r \ge 0.8$ ($+0.0394, p=0.0001$), transitivity ($+0.0579, p=0.0077$), mean clustering ($+0.0804, p=0.0003$), LCC fraction ($+0.0902, p=0.0110$), $\text{Dst} \le -100\ \text{nT}$ ($+0.0955, p=0.0084$), and the post-hoc fixed 30-station ($\ge 90\%$ 3-comp coverage) subset ($+0.0438, p=0.0004$, mean $29.55$ active stations / $422.2$ valid pairs).
   - Cross-latitude ($|\text{MLAT}| \ge 60^\circ \leftrightarrow <40^\circ$) edge fraction does not increase ($-0.0031, p=0.756$); normalized density $\rho_{\text{HL}}$ shows only a borderline raw DiD ($+0.0168, p=0.098$) that vanishes under `CMR-mean` ($+0.0059, p=0.235$). `CMR-coslat` reduces total density DiD by 63% ($+0.0196$).
3. **Confounder Controls, At-Risk Matching, & Single-Jump Mechanism**:
   - **Primary 49-pair At-Risk Controls** (disclosed residual imbalance: $\Delta\text{Dst}(-1)=-6.71\ \text{nT}$, $\text{SMD}=-0.64$; $\Delta\Delta_2\text{Dst}=-4.88\ \text{nT}$; $\Delta B_s=+2.62\ \text{nT}$, 1 control missing $B_s$): Raw $r \ge 0.7$ edge density DiD collapses to $+0.0178$ (95% CI $[-0.0098, +0.0455]$, $p=0.217$) and $\rho_{\text{HL}}$ to $-0.0009$ ($p=0.926$).
   - **Strict Hard-Caliper At-Risk Audit** (complete covariates, $|\Delta\text{Dst}(-1)|\le 10$, $|\Delta\Delta_2\text{Dst}|\le 5$, $|\Delta B_s|\le 3\ \text{nT}$): 28/49 existing pairs qualify ($\text{Raw DiD} = -0.0006, p=0.971$; $\text{CMR DiD} = +0.0043, p=0.843$) and 33/49 match under dedicated strict re-matching ($\text{Raw DiD} = -0.0102, p=0.539$; $\text{CMR DiD} = +0.0187, p=0.336$).
   - **Training-Fitted (2012–2021) Conditional Residuals**: Raw edge density residual $\text{DiD} = -0.0158$ ($p=0.209$); $\rho_{\text{HL}}$ residual $\text{DiD} = +0.0018$ ($p=0.841$).
   - **Leave-One-Peak-Hour-Out (11 h, $\ge 9$ common, $r \ge 0.7$)**: Dropping the single hour with max network $\mathrm{median}(|\Delta H|)$ lowers raw pre-crossing density by $-0.0216$ and raw quiet-control DiD by $-0.0138$ (95% CI $[-0.0260, -0.0034]$, $p=0.0134$, ~26% of total DiD), confirming substantial single-jump / SSC leverage (vividly illustrated in the May 2024 G5 storm snapshot at `2024-05-10 18:00 UTC end`, $\text{Dst}=+66\ \text{nT}$, $\rho=0.462$).
   - **1–2 h Directed Lag Precedence (Non-Causal)**: Raw $H \to L$ asymmetry at lag 1 h ($+0.0677, p=0.016$) and lag 2 h ($+0.0431, p=0.031$) disappears under `CMR-mean` ($-0.0064, p=0.609$; $+0.0017, p=0.813$).
4. **Physical Conclusion**: Pre-crossing network connectivity increases reflect **already-underway geomagnetic and solar-wind driving, global common-mode/ring-current responses, and single-hour impulse leverage** prior to the arbitrary $-50\ \text{nT}$ threshold—NOT an independent main-phase onset precursor or critical phase transition.

## Deliverables (`results/` & `../../evidence/physics/`)

- **Documentation**: [METHODS.md](METHODS.md), [DIRECTED_LAG_CARD.md](DIRECTED_LAG_CARD.md), `manifest.json`, `run.log`, `pytest.log`
- **Publication Figures (PDF + 300 DPI PNG)**: `figures/fig1_network_snapshots.*`, `figures/fig2_superposed_epoch.*`, `figures/fig3_confounders_and_sensitivity.*`, `figures/fig4_may2024_case_study.*`
- **Tables & Features**: `events_dst50.csv`, `events_dst100.csv`, `controls_*.csv`, `at_risk_matching_balance.csv`, `at_risk_strict_summary.csv`, `hourly_topology_2020_2024.csv.gz` (43,848 h), strictly causal `forecast_features.csv.gz` (113,976 h, 2012–2024, zero retrospective step masks/labels), `superposed_epoch_*.csv`, `summary_statistics.csv`, `confounder_regressions.csv`, `conditional_model_fit.csv`, `fixed_station_sensitivity.csv`, `single_jump_leave1out_sensitivity.csv`, `directed_lag_diagnostics.csv`, `may2024_hourly.csv`, `snapshot_{nodes,edges,summary}.csv`
- **Runnable Code Archive**: `evidence/physics/code/` (excludes `.venv`, `.git`, and raw station `.npz` series)
