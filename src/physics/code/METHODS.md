# Methodology: Geomagnetic Observatory Correlation Network Physics Verification

## 1. Data Interface & Causal Time Alignment

- Input: official QC dataset `../data/hourly_qc.npz` (`sha256=38f557e8b96798c6...`) loaded strictly via `np.load(..., allow_pickle=False)`. Per `hourly_qc_report.json`, 19,911 station-hours at station `MOS` (`mlat = 51.354°`) are masked: 19,903 QC1 hours spanning `2012-01-31T00`–`2014-07-09T09` UTC (49 contiguous runs) plus 8 QC2 hours (`2014-07-09T10`, `2014-07-25T08..11`, `2015-01-29T09..11` UTC); 2023–2024 is identical to `hourly.npz`. For physical verification tables, the 4 documented cross-step 1-hour differences (`LSA 2020-01-01T00`, `WMQ 2020-01-01T00`, `MOS 2015-01-30T08`, `MOS 2015-01-30T09`) are masked at their exact transition hour.
- **Strictly Causal Feature Export (`forecast_features.csv.gz`)**: Covers all 113,976 hours (2012–2024) with **zero** retrospective step-transition masks, no target labels, and no future or centered information, so external downstream risk-validation scripts remain strictly forward-only.
- Time grid: `time` (`datetime64[h]`, strictly continuous 1-hour UTC spacing). Each timestamp `time[t]` marks the **interval start** of hour $[t, t + 1\text{h})$. Hourly observations for index `t` are complete and causally publishable only at `time_end_utc = time[t] + 1h`.
- Both `time_start_utc` (`time[t]`) and `time_end_utc` (`time[t] + 1h`) are explicitly recorded in all hourly tables.
- Horizontal field magnitude: $H_i(t) = \sqrt{X_i(t)^2 + Y_i(t)^2}$ (`NaN` whenever either $X$ or $Y$ is missing).
- Hourly first difference: $\Delta H_i(t) = H_i(t) - H_i(t - 1)$ computed **directly on the continuous hourly grid** without dropping missing timestamps prior to differencing.

## 2. Dynamic Correlation Network Definition

- **Rolling Window**: At hour $t$, the network uses the past **12 consecutive hourly differences** $\{\Delta H_i(t-11), \dots, \Delta H_i(t)\}$, generated from **13 consecutive complete hourly $H$ samples** $\{H_i(t-12), \dots, H_i(t)\}$. This uses zero future information beyond `time_end_utc = time[t] + 1h`.
- **Active Stations ($V_t$)**: Station $i$ is active at hour $t$ iff it has $\ge 10$ finite $\Delta H_i$ entries in the 12-hour window and non-zero population variance ($\sigma^2 > 10^{-12}\ \text{nT}^2$).
- **Evaluable Pairs ($P_{\text{valid}}(t)$)**: Unordered pair $\{i, j\}$ ($i < j$) is evaluable iff both stations have $\ge 10$ **common** finite $\Delta H$ hours in the window and both have variance $> 10^{-12}\ \text{nT}^2$ on their common valid subset.
- **Edges ($E_t(\theta)$)**: Undirected positive-correlation edge $\{i, j\} \in E_t(\theta)$ iff $\{i, j\} \in P_{\text{valid}}(t)$ and exact pairwise-deleted Pearson $r_{ij}(t) \ge \theta$.
  - Primary threshold: $\theta = 0.7$.
  - Sensitivity thresholds: $\theta \in \{0.6, 0.8\}$.
- **Dynamic-Denominator Topology Metrics** (all computed with time-varying denominators at hour $t$, returning `NaN` when the denominator is invalid/zero):
  1. Mean degree: $\langle k \rangle(t) = 2|E_t| / |V_t|$ ($|V_t| \ge 2$).
  2. Edge density: $\rho(t) = |E_t| / |P_{\text{valid}}(t)|$.
  3. Global transitivity: $T(t) = 3 \times \text{triangles} / \text{connected triples}$ ($0$ when no wedges exist and $|V_t| \ge 3$).
  4. Mean local clustering: $C(t) = |V_t|^{-1} \sum_{i \in V_t} c_i(t)$ with $c_i = 0$ for $k_i < 2$.
  5. Largest connected component fraction: $S_{\text{LCC}}(t) = |C_{\max}(t)| / |V_t|$.
  6. Cross-latitude High ($|\text{MLAT}| \ge 60^\circ$) $\leftrightarrow$ Low ($|\text{MLAT}| < 40^\circ$):
     - Edge fraction: $f_{\text{HL}}(t) = |E_t^{\text{HL}}| / |E_t|$ (`NaN` if $|E_t| = 0$).
     - Possible-edge normalized density: $\rho_{\text{HL}}(t) = |E_t^{\text{HL}}| / |P_{\text{valid}}^{\text{HL}}(t)|$.
  7. Fallback High ($|\text{MLAT}| \ge 60^\circ$) $\leftrightarrow$ Rest ($|\text{MLAT}| < 60^\circ$): $f_{\text{H,rest}}(t)$ and $\rho_{\text{H,rest}}(t)$ for robustness when high-latitude station counts are small.
  8. Fixed-bin equal-weight Nightside High-Latitude subgraph density (`nightside_high_density`): active stations with $|\text{MLAT}| \ge 60^\circ$ and centered-dipole Magnetic Local Time $\text{MLT} \in [18, 6)\ \text{h}$ evaluated at interval midpoint $\text{UT} + 0.5\text{h}$, using equal station weights and dynamic valid-pair denominator (`NaN` when fewer than 2 valid stations fall in the bin).
- **Retained Coverage**: Hourly topology tables are retained across **2020–2024** (`hourly_topology_2020_2024.csv.gz`) to support external SuperMAG/SOPHIE substorm matching validation.

## 3. Common-Mode Removal (CMR) Sensitivity

To distinguish genuine inter-station topological coupling from global simultaneous amplitude shifts (e.g., symmetric ring current or magnetopause compression):
- **CMR-mean (primary sensitivity)**: At each hour $s$ independently (strictly causal), subtract the instantaneous spatial mean across all finite stations ($\ge 3$ stations): $\Delta H_i^{\text{cmr}}(s) = \Delta H_i(s) - \overline{\Delta H}(s)$.
- **CMR-coslat (auxiliary dipole ring-current sensitivity)**: At each hour $s$, regress $\Delta H_i(s)$ cross-sectionally on $[1, \cos(\text{MLAT}_i)]$ across valid stations ($\ge 4$) and retain residuals.
- **Amplitude & Common-Mode Diagnostics**: Track median 12-hour station std $\sigma(\Delta H)$ and the common-mode explained variance ratio $\text{EVR}_{\text{cm}}(t) = \text{Var}(\overline{\Delta H}) / \text{mean}_i \text{Var}(\Delta H_i)$.
- **Post-Hoc Fixed Common-Station Sensitivity (`fixed_station_sensitivity.csv`)**: Because mean hourly active station availability varies between 2023 and 2024, we conduct a strictly post-hoc sensitivity check restricted to the fixed subset of stations with $\ge 90\%$ 3-component completeness in each of 2012–2021, 2022, and 2023–2024, repeating the primary $r \ge 0.7$ comparisons on the identical 2023–2024 events and controls (reporting exact active station and evaluable pair counts). The primary analysis retains all 68 dynamic stations; the fixed subset is never used to train forecasting models.
- **Single-Jump Leave-One-Peak-Hour-Out Mechanism Check (`single_jump_leave1out_sensitivity.csv`)**: To test whether a single large global jump (e.g., an SSC impulse) mechanically drives Pearson correlation inflation inside a 12-hour window, we remove the single hour $s^*$ with maximum network-wide $\mathrm{median}_i(|\Delta H_i(s)|)$ on the common time axis, recompute $r \ge 0.7$ edge density (and $\rho_{\text{HL}}$, LCC) on the remaining 11 hours requiring $\ge 9$ common valid observations, and compare directly on the exact same 49 quiet and 49 at-risk pairs (`L1O minus Original`).

## 4. Independent 2023–2024 Test Events & Matched Quiet Controls

- **Primary Events ($\text{Dst} \le -50\ \text{nT}$)**: Hour $t_0 \in [\text{2023-01-01T00}, \text{2024-12-31T23}]$ with $\text{Dst}[t_0] \le -50\ \text{nT}$ and all 24 preceding hours $\text{Dst}[t_0-24 \dots t_0-1]$ finite and $> -50\ \text{nT}$, with available $[-36, +24]\ \text{h}$ buffer.
- **Secondary Events ($\text{Dst} \le -100\ \text{nT}$)**: Identical first-crossing rule at $-100\ \text{nT}$.
- **Non-Overlapping Declustering**: All qualifying crossings are cataloged (`events_dst50.csv`, `events_dst100.csv`) with explicit `overlaps_prev_48h`, `is_nonoverlap_48h`, and `is_nonoverlap_60h` flags. Primary inference uses the strictly non-overlapping ($\ge 48\ \text{h}$ separated) set so $[-24, +24]\ \text{h}$ windows never overlap; full-event sensitivity is reported alongside.
- **Matched Quiet Controls**: Within 2023–2024, each event is deterministically paired 1-to-1 to a unique quiet epoch $t_c$ satisfying:
  1. Exact same UT hour ($\text{UT}(t_c) = \text{UT}(t_0)$).
  2. Same season ($|\Delta\text{DOY}| \le 45$ days circularly).
  3. Undisturbed over $[t_c - 36, t_c + 24]\ \text{h}$: all Dst finite, $\min \text{Dst} > -20\ \text{nT}$ and $\max|\text{Dst}| < 40\ \text{nT}$ (Tier 1; deterministic fallback Tier 2: $> -30\ \text{nT}$ and $< 50\ \text{nT}$ if no Tier 1 candidate exists, explicitly logged).
  4. Separated by $\ge 72\ \text{h}$ from every detected $-50\ \text{nT}$ storm crossing and $\ge 48\ \text{h}$ from other selected controls.
- **At-Risk Matched Controls (`controls_at_risk_*.csv`, `at_risk_matching_balance.csv`, `at_risk_strict_summary.csv`)**: Because most $-50\ \text{nT}$ crossings already exhibit depressed ($\le -30\ \text{nT}$) and declining Dst during $[-3, -1]\ \text{h}$, every event also receives a 1-to-1 non-event "at-risk" control aligned at $\tau = -1$:
  1. Candidate $t_c$ does NOT cross $\le \theta_{\text{Dst}}$ anywhere in $[t_c - 24, t_c + 12]\ \text{h}$ and is separated by $\ge 48\ \text{h}$ from any storm crossing (and $\ge 24\ \text{h}$ from other at-risk controls).
  2. Primary 49-pair matching minimizes standardized distance on $\text{Dst}(-1)$, 2-hour trend $\text{Dst}(-1) - \text{Dst}(-3)$, and southward IMF $B_s$ averaged over $[-3, -1]\ \text{h}$ (missing $B_s$ receives a finite fallback penalty of 1.0 SD; missingness and residual imbalance are explicitly audited in `at_risk_matching_balance.csv` via pre/post means, SDs, SMD, and mean/median/max absolute paired differences).
  3. **Strict Hard-Caliper Audit (`controls_at_risk_strict_dst50.csv`, `at_risk_strict_summary.csv`)**: Reports exact sample size and DiD for complete-covariate pairs satisfying hard bounds $|\Delta \text{Dst}(-1)| \le 10\ \text{nT}$, $|\Delta(\Delta_2\text{Dst})| \le 5\ \text{nT}$, and $|\Delta B_s| \le 3\ \text{nT}$ (both by filtering the primary 49 pairs and by dedicated strict-caliper re-matching).
  4. Every event record explicitly outputs `dst_m3`, `dst_m2`, `dst_m1`, `dst_0`, `ddst_m3_to_m1`, `dst_m1_le_m30`, and `dst_falling_m3_to_m1`.
- **Training-Period Conditional Residual Model (`conditional_model_fit.csv`)**: Strictly on training hours (`2012-01-01` to `2021-12-31`, zero validation/test leakage), we fit a bounded piecewise-linear Ridge conditional expectation model $\hat{M}(t) = \mathbb{E}[M(t) \mid \text{Dst}, \text{hinges}(\text{Dst}), \Delta_2\text{Dst}, \Delta_6\text{Dst}, \min_{12\text{h}}\text{Dst}, B_s, V, P_{\text{dyn}}, E_y, \log(1+E_y), N_{\text{active}}, \text{UT}, \text{DOY}]$ and evaluate the frozen residual $\tilde{M}(t) = M(t) - \hat{M}(t)$ on 2023–2024 test events.

## 5. Superposed Epoch Inference, Confounder Controls & Scientific Caveats

- **Pre-Crossing vs Disjoint Far-Pre Baseline**:
  - Pre-crossing window: $\tau \in \{-3, -2, -1\}\ \text{h}$ (strictly before $t_0$).
  - Far-pre baseline: $\tau \in [-24, -15]\ \text{h}$ (10 hours; chosen so its 12-hour rolling windows $[-35, -15]\ \text{h}$ have **strictly zero $\Delta H$ sample overlap** with the pre-crossing window $[-14, -1]\ \text{h}$). Sensitivity against $[-24, -13]\ \text{h}$ is also reported.
- **Event-Level Uncertainty**: All confidence intervals (95% percentile bootstrap, $B = 10{,}000$) and two-sided p-values (exact $2^E$ sign-flip permutation for $E \le 14$, Monte Carlo $10{,}000$ flips for $E > 14$) treat **events** (not autocorrelated hours) as the independent unit.
- **Confounder Control Regressions**: Nested OLS with pair-clustered CR1 robust standard errors comparing storm vs control pre-crossing metrics before and after controlling:
  - `M1`: Contemporaneous Dst, 3h & 6h Dst trends (`ddst_3h`, `ddst_6h`), and 12h min Dst.
  - `M2`: + 12h solar-wind drivers ($B_s = \max(0, -B_z)$, $V$, $P_{\text{dyn}}$, $E_y = V B_s \times 10^{-3}$).
  - `M3`: + 12h $\Delta H$ RMS amplitude and common-mode EVR.
- **Non-Overclaiming Rule**: Because Dst crossing $-50\ \text{nT}$ typically occurs *after* southward IMF arrival and the onset of main-phase Dst descent, any network elevation in $[-3, -1]\ \text{h}$ must **never** be interpreted as a main-phase onset predictor or a critical phase transition / critical slowing down signature. Similarly, 1–2h lagged cross-correlations (`High -> Low` vs `Low -> High`) are strictly **statistical temporal-precedence diagnostics** on hourly $\Delta H$ and must **never** be interpreted as physical energy transport or causal directionality.
