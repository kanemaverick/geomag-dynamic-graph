> 交付版的文件位置和重建命令见 [受控复现实验清单](../audit/REPRODUCE.md)。请在新建工作区执行。

# Independent Evaluation of Geomagnetic Ground-Station Correlation Network Changes Around SOPHIE Substorm Onsets (2022)

## 1. Overview & Pre-Registered Design

This repository provides a fully reproducible, independent pipeline testing whether horizontal geomagnetic field correlation networks across 24 public Northern Hemisphere WDC Edinburgh minute-mean observatories exhibit systematic effective edge-density changes before and after isolated substorm expansion onsets in the public SOPHIE (EPT80) catalog during calendar year **2022**.

- **Primary Signal (strictly causal)**:
  - Horizontal field magnitude $H(t) = \sqrt{X(t)^2 + Y(t)^2}$ [units: **nT**], computed from WDC Edinburgh `XYZF` minute means (cross-checked against WDC `HDZF` on ESK March 2022: `max |ΔH| = 0.0508 nT`, `corr(ΔH) = 0.99978`).
  - Strictly causal 1-minute backward difference $\Delta H(t) = H(t) - H(t - 1\text{ min})$ [units: **nT/min**]. Missing minutes remain `NaN` (zero gap filling, zero cross-hour or future interpolation).
- **Network Metric**:
  - Causal trailing 30-minute window ending at completed UTC minute $t$: $\Delta H$ samples on $[t - 29, t]$ (using $H$ on $[t - 30, t]$, zero future leakage).
  - Exact pairwise-complete Pearson correlation $r_{ij}(t)$ across active stations ($\ge 25$ valid minutes in window) and valid pairs ($\ge 25$ common valid minutes, non-zero variance), requiring $\ge 10$ active stations and $\ge 45$ valid pairs.
  - **Effective edge density** $D(t) \in [0, 1]$ (dimensionless): fraction of valid pairs with $r_{ij}(t) \ge 0.7$.
- **Matched Control & Estimand**:
  - Same-month, same-UT, different-day quiet controls matched **without replacement** ($\ge 180$ min inter-control separation; zero SOPHIE `Phase == 2` onset and zero active `Phase == 2` interval within $\pm 90$ min).
  - **Difference-in-Differences (DiD)** comparing Pre-onset `[-15, -5]` min and Post-onset `[+5, +15]` min against Past Baseline `[-55, -35]` min, with **2,000-resample event-date clustered bootstrap** 95% confidence intervals.
  - Supplementary windows: `late_post` `[+20, +35]` min ($\Delta H$ spans `[-9, +35]` min; $H$ spans `[-10, +35]` min) and `strict_post` `[+31, +45]` min (100% strictly post-onset: $\Delta H$ spans `[+2, +45]` min).

## 2. Public Data Sources & Verification

1. **SOPHIE EPT80 Substorm Phase Catalog (Data A)**:
   - Citation: Forsyth, C., et al. (2015), *JGR Space Physics*, 120, 10592–10606.
   - UCL Research Data Repository DOI: `https://doi.org/10.5522/04/25671921.v1`
   - Direct download URL: `https://ndownloader.figshare.com/files/45803754`
   - Verified MD5: `82f9fcf273a8d0300492ee3ee7dee848` (9,232,717 bytes; derived from SuperMAG SML, not raw magnetometers).
2. **WDC Edinburgh Minute-Mean Magnetometer Data (Data B)**:
   - Portal & Guide: `https://wdc.bgs.ac.uk/how-to-guide`
   - OpenAPI Spec: `https://wdcapi.bgs.ac.uk/openapi.json`
   - Availability endpoint: `/data/data-availability/minute?start_dt=2022-01-01&end_dt=2022-12-31`
   - Download endpoint: `/data/zipped-data/minute/{obs_code}?years=2022&months=1,2,3,4,5,6,7,8,9,10,11,12&file_format=csv&orientation=XYZF&group_by=month`
   - 24 Northern Hemisphere stations (all **Definitive** quality in 2022): `THL, RES, HRN, GDH, BJN, BRW, YKC, FCC, KIR, CMO, LRV, LYC, SIT, LER, NUR, UPS, OTT, SHU, ESK, NVS, BOU, NGK, CLF, MMB`.
   - Exact download URLs, byte counts, and SHA-256 hashes are recorded in `metadata/download_manifest.csv`; observatory attributions (with personal emails/phones redacted) are in `metadata/acknowledgements.txt`.

## 3. Environment & Dependencies

Tested on Python 3.13.5 (Anaconda) with:
```text
numpy>=2.0,<3.0
scipy>=1.13,<2.0
pandas>=2.2,<3.0
matplotlib>=3.8,<4.0
requests>=2.31,<3.0
```
See `src/requirements.txt`. Peak memory usage is `< 1.2 GB` (well within `< 4 GB`), concurrency is capped at `<= 3` workers, and total local disk footprint including raw WDC zips and `.npz` cache is `~260 MB` (`< 5 GB`).

## 4. Reproducible Run Commands

Place `SOPHIEdataset.csv` at `<SOPHIE_CSV>` (or let `02_prepare_events.py` automatically download and verify its MD5) and run from a writable working directory `<WORK_ROOT>`:

```bash
# 1. Download 2022 WDC Edinburgh minute means (max 3 concurrent workers) & build compact H grid
python src/01_download_wdc.py --work-root <WORK_ROOT> --workers 3

# 2. Filter SOPHIE 2022 isolated onsets and match same-month same-UT quiet controls without replacement
python src/02_prepare_events.py --work-root <WORK_ROOT> --sophie-path <SOPHIE_CSV>

# 3. Compute causal 30-min Pearson correlation networks, 2,000-rep event-date cluster bootstrap & sensitivities
python src/03_network_analysis.py --work-root <WORK_ROOT>

# 4. Generate publication-grade PDF and PNG figures
python src/04_make_figures.py --work-root <WORK_ROOT>

# 5. Run independent numerical cross-validation (scipy.stats.pearsonr, strict causality, recount, DiD parity)
python src/05_cross_validate.py --work-root <WORK_ROOT> --sophie-path <SOPHIE_CSV>

# 6. Run unit tests
python -m unittest discover -s src/tests -v
```

## 5. Deliverable Inventory

- `RESULTS_ZH.md`: Detailed Chinese scientific & methodological report (all filter counts, units, window-overlap geometry, sensitivity analyses, H vs ΔH mechanism, literature comparison, shared-origin caveats).
- `figures/`:
  - `fig1_network_map_and_coverage.{pdf,png}`: 24-station Northern Hemisphere polar map, 2022 monthly completeness heatmap, and monthly matched SOPHIE onset counts.
  - `fig2_superposed_epoch_primary.{pdf,png}`: Primary causal $\Delta H$ ($r \ge 0.7$) superposed epoch density, explicit causal trailing window-overlap diagram, paired Substorm − Control curve, and 2,000-resample cluster bootstrap DiD distributions.
  - `fig3_sensitivity_and_decomp.{pdf,png}`: Threshold/subgroup/star-gap forest plot, same-axis Level $H$ vs First-difference $\Delta H$ DiD comparison, dipole latitude-band pair decomposition, and causal vs non-causal centered window diagnostic.
- `results/`:
  - `filter_counts.csv`: Stepwise SOPHIE filter audit (`9797 → 3809 → 2502 → 1287 → 523 → 522 → 488`).
  - `events_and_controls_utc.csv`: Complete UTC manifest of isolated 2022 events, matched controls, and star-missing gap flags.
  - `per_event_table.csv`: Per-event station counts, window densities, Δsub, Δctrl, DiD (primary ΔH, level H, and paired H − ΔH).
  - `superposed_curves_1min.csv` & `superposed_curves_5min.csv`: Low-dimensional superposed epoch curves with 95% event-date cluster-bootstrap bands.
  - `grouped_did_summary.csv`: Primary, threshold, star-gap exclusion, signal-definition, resolution, fixed-station, subgroup, and latitude-band DiD summaries.
  - `paired_H_vs_dH_comparison.csv`: Paired `H − ΔH` DiD contrast on the identical `N = 488` event sample.
  - `matching_audit.json`, `window_overlap_audit.json`, `cross_validation_report.json`: Machine-readable verification and audit reports.
- `metadata/`: `station_metadata.csv`, `download_manifest.csv`, `data_quality_summary.csv`, `prompt_candidate_availability_2022.csv`, `hdzf_xyzf_crosscheck.json`, `acknowledgements.txt` (PII-sanitized).
- `logs/pipeline_run.log`: Sanitized full execution, cross-validation, and unit-test log.
- `src/`: Complete standalone source code, `requirements.txt`, and `tests/test_pipeline.py`.
