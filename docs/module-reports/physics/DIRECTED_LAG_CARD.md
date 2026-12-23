# Methodological Card: 1–2 h Directed Lag Cross-Correlation Diagnostic

> **Scope Warning**: This diagnostic measures **hourly statistical temporal precedence** only. It MUST **NOT** be interpreted as physical energy transport, magnetosphere–ionosphere causal directionality, or station-to-station signal propagation.

## 1. Exact Mathematical Definition

For any target hour $t$ (causal publication timestamp `time_end_utc = time[t] + 1 h`) and lag $\ell \in \{1, 2\}\ \text{h}$:

- **Follower window** ($W = 12$ hours): $Y_j = \{\Delta H_j(s)\}_{s = t-11}^{t}$.
- **Leader window** ($W = 12$ hours, strictly causal): $X_i = \{\Delta H_i(s - \ell)\}_{s = t-11}^{t}$.
- **Pairwise-deleted lagged Pearson correlation**:
  $$R_{ij}^{(\ell)}(t) = \mathrm{corr}\bigl(X_i, Y_j \mid m_{ij}^{(\ell)}\bigr)$$
  evaluated strictly on common finite hours $m_{ij}^{(\ell)}(s) = \mathrm{finite}(\Delta H_i(s-\ell)) \land \mathrm{finite}(\Delta H_j(s))$, requiring $\sum_s m_{ij}^{(\ell)}(s) \ge 10$ and population variance $> 10^{-12}\ \text{nT}^2$ for both $X_i$ and $Y_j$ on their common valid subset ($i \neq j$).
- **Magnetic Latitude Bands**:
  - High latitude ($H$): $|\mathrm{MLAT}| \ge 60^\circ$.
  - Low/mid latitude ($L$): $|\mathrm{MLAT}| < 40^\circ$.
- **Directional Summaries & Asymmetry**:
  - Threshold-free mean lagged correlation: $\bar{r}_{H\to L}(\ell, t)$ and $\bar{r}_{L\to H}(\ell, t)$, with asymmetry $\Delta\bar{r}(\ell, t) = \bar{r}_{H\to L}(\ell, t) - \bar{r}_{L\to H}(\ell, t)$.
  - Thresholded directed densities at $\theta \in \{0.5, 0.7\}$: $\rho_{H\to L}^{(\theta)}(\ell, t)$ and $\rho_{L\to H}^{(\theta)}(\ell, t)$, normalized by the exact dynamic count of valid $(H, L)$ or $(L, H)$ pairs at hour $t$, with asymmetry $\Delta\rho^{(\theta)} = \rho_{H\to L}^{(\theta)} - \rho_{L\to H}^{(\theta)}$.
- Computed identically on both **Raw $\Delta H$** and **Common-Mode-Removed (CMR-mean) $\Delta H^{\mathrm{cmr}}$**.

## 2. Explicit Scientific Boundaries & Interpretation Limits

1. **Temporal Resolution Mismatch**: Magnetospheric convection, substorm expansion, and DP2/auroral-to-equatorial electric-field penetration operate on **second-to-minute** timescales, far shorter than 1-hour averaging. Hourly lag correlations cannot resolve fast physical propagation.
2. **Differential Decay / Autocorrelation Confounding**: High-latitude auroral electrojets respond rapidly and recover quickly, whereas the low-latitude symmetric ring current integrates solar-wind energy over hours (Burton/O'Brien–McPherron relaxation). Under shared solar-wind driving, a fast-peaking signal correlated with a slower-integrating signal naturally produces apparent $H \to L$ lag asymmetry in **raw** $\Delta H$ even without direct inter-station energy transfer.
3. **Common-Mode Sensitivity Check**: Comparing Raw vs CMR-mean tests whether apparent $H \to L$ asymmetry is driven by global shared modes. When Raw $\Delta\bar{r}$ collapses toward zero after CMR-mean removal, that confirms the raw asymmetry reflects shared global/solar-wind response timescales rather than direct high-to-low station-to-station propagation.
4. **No Causal Claim**: All results in `directed_lag_diagnostics.csv` and Fig. 3(c) are reported strictly as descriptive temporal-precedence diagnostics, never causal or energetic transfer evidence.
