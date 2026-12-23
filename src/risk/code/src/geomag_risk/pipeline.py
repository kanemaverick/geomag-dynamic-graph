"""End-to-end frozen out-of-sample evaluation pipeline for exploratory risk verification."""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

from . import __version__
from .data_io import load_and_verify_inputs
from .features import (
    MODEL_A_COLS,
    MODEL_B_COLS,
    MODEL_C_COLS,
    NESTED_FEATURE_SETS,
    build_continuous_feature_frame,
    get_feature_metadata,
)
from .metrics import (
    calendar_block_paired_bootstrap,
    calibration_bins_table,
    compute_frozen_threshold,
    compute_scalar_metrics,
    evaluate_alerts_1to1,
)
from .models import FittedModelBundle, fit_frozen_gbt, fit_frozen_logreg
from .plotting import (
    plot_fig1_pr_roc_calibration,
    plot_fig2_marginal_deltas_bootstrap,
    plot_fig3_event_alerts_and_leadtime,
    plot_fig4_logreg_coefficients,
)

LOGGER = logging.getLogger("geomag_risk")


def run_risk_pipeline(
    *,
    npz_path: Path,
    forecast_features_path: Path,
    out_dir: Path,
    n_boot: int = 2000,
    seed_7d: int = 20261223,
    seed_14d: int = 20261224,
) -> dict[str, Any]:
    """Execute the full frozen out-of-sample risk pipeline and export all artifacts to out_dir."""
    t0_wall = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading and verifying hourly_qc.npz and forecast_features.csv.gz ...")
    inputs, _ = load_and_verify_inputs(npz_path, forecast_features_path, load_B=False)

    LOGGER.info("Building strictly causal continuous-grid feature frame and event catalog ...")
    full_df, event_catalog, feature_audit = build_continuous_feature_frame(inputs)

    feature_meta = get_feature_metadata()
    feature_meta_df = pd.DataFrame([m.__dict__ for m in feature_meta])

    # Split views (note: full continuous calendar frames preserved for calendar-block bootstrap!)
    train_cal = full_df[full_df["split"] == "train"].copy()
    val_cal = full_df[full_df["split"] == "val"].copy()
    test_cal = full_df[full_df["split"] == "test"].copy()

    train_el = train_cal[train_cal["is_eligible_eval"]].reset_index(drop=True)
    val_el = val_cal[val_cal["is_eligible_eval"]].reset_index(drop=True)
    test_el = test_cal[test_cal["is_eligible_eval"]].reset_index(drop=True)

    y_train = train_el["y_3h_cross50"].to_numpy(dtype=np.int64)
    y_val = val_el["y_3h_cross50"].to_numpy(dtype=np.int64)
    y_test = test_el["y_3h_cross50"].to_numpy(dtype=np.int64)

    LOGGER.info(
        "Eligible samples — Train: %d (%d pos, %.5f) | Val: %d (%d pos, %.5f) | Test: %d (%d pos, %.5f)",
        len(train_el),
        int(y_train.sum()),
        float(y_train.mean()),
        len(val_el),
        int(y_val.sum()),
        float(y_val.mean()),
        len(test_el),
        int(y_test.sum()),
        float(y_test.mean()),
    )

    # Fit frozen nested models STRICTLY on Train (2012-2021) eligible rows
    bundles: dict[str, FittedModelBundle] = {}
    for tier in ("A", "B", "C"):
        cols = NESTED_FEATURE_SETS[tier]
        LOGGER.info("Fitting frozen logreg_%s (%d continuous + %d mask cols) ...", tier, len(cols), len(cols))
        bundles[f"logreg_{tier}"] = fit_frozen_logreg(train_el, y_train, cols, tier=tier)
        LOGGER.info(
            "  logreg_%s converged=%s n_iter=%d max_abs_grad=%.2e max_diff_newton=%.2e",
            tier,
            bundles[f"logreg_{tier}"].diagnostics["converged"],
            bundles[f"logreg_{tier}"].diagnostics["n_iter"],
            bundles[f"logreg_{tier}"].diagnostics["max_abs_grad_at_solution"],
            bundles[f"logreg_{tier}"].diagnostics["stability_max_coef_diff_vs_newton_cg"],
        )
        LOGGER.info("Fitting auxiliary frozen gbt_%s (depth=3, 120 trees, lr=0.05, no early stop) ...", tier)
        bundles[f"gbt_{tier}"] = fit_frozen_gbt(train_el, y_train, cols, tier=tier)

    # Score full calendar splits (assign NaN outside eligible eval rows to prevent accidental misuse)
    model_order = ("logreg_A", "logreg_B", "logreg_C", "gbt_A", "gbt_B", "gbt_C")
    for cal_df in (val_cal, test_cal):
        el_mask = cal_df["is_eligible_eval"].to_numpy(dtype=bool)
        for mid in model_order:
            preds = np.full(len(cal_df), np.nan, dtype=np.float64)
            preds[el_mask] = bundles[mid].predict_proba(cal_df.loc[el_mask])
            cal_df[f"p_{mid}"] = preds

    # Also score train eligible rows strictly for fit sanity reporting (clearly labeled "train_in_sample")
    for mid in model_order:
        train_el[f"p_{mid}"] = bundles[mid].predict_proba(train_el)
    val_el = val_cal[val_cal["is_eligible_eval"]].reset_index(drop=True)
    test_el = test_cal[test_cal["is_eligible_eval"]].reset_index(drop=True)

    # Freeze alert thresholds STRICTLY from Val 2022 eligible predicted probabilities (unlabeled P99)
    frozen_thresholds: dict[str, float] = {}
    for mid in model_order:
        th = compute_frozen_threshold(val_el[f"p_{mid}"].to_numpy(dtype=np.float64), q=0.99)
        frozen_thresholds[mid] = th
        LOGGER.info("Frozen Val-2022 P99 threshold for %s: %.6f", mid, th)

    # Compute scalar probabilistic metrics & calibration bins
    metric_rows: list[dict[str, Any]] = []
    calib_frames: list[pd.DataFrame] = []
    for sname, sdf in (("train_in_sample", train_el), ("val", val_el), ("test", test_el)):
        y_s = sdf["y_3h_cross50"].to_numpy(dtype=np.int64)
        for mid in model_order:
            p_s = sdf[f"p_{mid}"].to_numpy(dtype=np.float64)
            m = compute_scalar_metrics(y_s, p_s)
            fam, tier = mid.split("_")
            metric_rows.append(
                {
                    "split": sname,
                    "model_id": mid,
                    "family": fam,
                    "tier": tier,
                    "threshold_p99_val2022": frozen_thresholds[mid],
                    **m,
                }
            )
            if sname in ("val", "test"):
                calib_frames.append(calibration_bins_table(y_s, p_s, model_id=mid, split=sname))

    metrics_df = pd.DataFrame(metric_rows)
    calib_df = pd.concat(calib_frames, ignore_index=True)

    # Operational alerting with 3h cooldown & 1-to-1 matching on Val (2022) and Test (2023-2024)
    alert_summary_rows: list[dict[str, Any]] = []
    val_alerts_list: list[pd.DataFrame] = []
    test_alerts_list: list[pd.DataFrame] = []
    val_events_list: list[pd.DataFrame] = []
    test_events_list: list[pd.DataFrame] = []

    val_ev_cat = event_catalog[event_catalog["split"] == "val"].copy()
    test_ev_cat = event_catalog[event_catalog["split"] == "test"].copy()

    for mid in model_order:
        th = frozen_thresholds[mid]
        a_val, e_val, s_val = evaluate_alerts_1to1(
            val_cal, val_ev_cat, prob_col=f"p_{mid}", model_id=mid, split_name="val", threshold=th, cooldown_hours=3
        )
        a_test, e_test, s_test = evaluate_alerts_1to1(
            test_cal, test_ev_cat, prob_col=f"p_{mid}", model_id=mid, split_name="test", threshold=th, cooldown_hours=3
        )
        val_alerts_list.append(a_val)
        test_alerts_list.append(a_test)
        val_events_list.append(e_val)
        test_events_list.append(e_test)
        alert_summary_rows.extend([s_val, s_test])

    alert_summary_df = pd.DataFrame(alert_summary_rows)
    val_alerts_df = pd.concat(val_alerts_list, ignore_index=True)
    test_alerts_df = pd.concat(test_alerts_list, ignore_index=True)
    val_events_df = pd.concat(val_events_list, ignore_index=True)
    test_events_df = pd.concat(test_events_list, ignore_index=True)

    # Calendar-time contiguous block paired bootstrap (7-day primary & 14-day sensitivity on Test; 7-day on Val)
    LOGGER.info("Running paired calendar-block bootstrap (B=%d) on Test (7d & 14d) and Val (7d) ...", n_boot)
    boot_model_frames: list[pd.DataFrame] = []
    boot_contrast_7d_frames: list[pd.DataFrame] = []
    boot_contrast_14d_frames: list[pd.DataFrame] = []
    boot_val_7d_frames: list[pd.DataFrame] = []
    boot_meta_all: dict[str, Any] = {}

    for fam in ("logreg", "gbt"):
        pcols = {t: f"p_{fam}_{t}" for t in ("A", "B", "C")}
        m7, c7, meta7 = calendar_block_paired_bootstrap(
            test_cal, pcols, block_days=7, n_boot=n_boot, seed=seed_7d, family_label=fam
        )
        m14, c14, meta14 = calendar_block_paired_bootstrap(
            test_cal, pcols, block_days=14, n_boot=n_boot, seed=seed_14d, family_label=fam
        )
        mv7, cv7, metav7 = calendar_block_paired_bootstrap(
            val_cal, pcols, block_days=7, n_boot=n_boot, seed=seed_7d + 100, family_label=fam
        )
        m7["split"] = "test"
        m14["split"] = "test"
        mv7["split"] = "val"
        c7["split"] = "test"
        c14["split"] = "test"
        cv7["split"] = "val"

        boot_model_frames.extend([m7, m14, mv7])
        boot_contrast_7d_frames.append(c7)
        boot_contrast_14d_frames.append(c14)
        boot_val_7d_frames.append(cv7)
        boot_meta_all[f"test_{fam}_7d"] = meta7
        boot_meta_all[f"test_{fam}_14d"] = meta14
        boot_meta_all[f"val_{fam}_7d"] = metav7

    boot_models_df = pd.concat(boot_model_frames, ignore_index=True)
    boot_contrasts_7d_df = pd.concat(boot_contrast_7d_frames, ignore_index=True)
    boot_contrasts_14d_df = pd.concat(boot_contrast_14d_frames, ignore_index=True)
    boot_contrasts_val_7d_df = pd.concat(boot_val_7d_frames, ignore_index=True)

    # Export tables
    LOGGER.info("Writing CSV / CSV.GZ / JSON tables to %s ...", out_dir.name)
    feature_meta_df.to_csv(out_dir / "feature_manifest.csv", index=False)

    logreg_coefs_df = pd.concat([bundles[f"logreg_{t}"].coef_table for t in ("A", "B", "C")], ignore_index=True)
    logreg_coefs_df.to_csv(out_dir / "logreg_coefficients.csv", index=False)

    gbt_imp_df = pd.concat([bundles[f"gbt_{t}"].coef_table for t in ("A", "B", "C")], ignore_index=True)
    gbt_imp_df.to_csv(out_dir / "gbt_feature_importances.csv", index=False)

    diag_df = pd.DataFrame([bundles[m].diagnostics for m in model_order])
    diag_df.to_csv(out_dir / "model_diagnostics.csv", index=False)

    event_catalog.to_csv(out_dir / "events_catalog_2012_2024.csv", index=False)
    metrics_df.to_csv(out_dir / "metrics_summary.csv", index=False)
    calib_df.to_csv(out_dir / "calibration_bins.csv", index=False)
    alert_summary_df.to_csv(out_dir / "alert_summary.csv", index=False)
    val_alerts_df.to_csv(out_dir / "alerts_val_2022.csv", index=False)
    test_alerts_df.to_csv(out_dir / "alerts_test_2023_2024.csv", index=False)
    val_events_df.to_csv(out_dir / "events_eval_val_2022.csv", index=False)
    test_events_df.to_csv(out_dir / "events_eval_test_2023_2024.csv", index=False)

    boot_models_df.to_csv(out_dir / "bootstrap_models_ci.csv", index=False)
    boot_contrasts_7d_df.to_csv(out_dir / "bootstrap_contrasts_test_7d.csv", index=False)
    boot_contrasts_14d_df.to_csv(out_dir / "bootstrap_contrasts_test_14d.csv", index=False)
    boot_contrasts_val_7d_df.to_csv(out_dir / "bootstrap_contrasts_val_7d.csv", index=False)

    # Full continuous hourly prediction tables (retaining full calendar grid + eligibility mask + timestamps)
    pred_cols = [
        "t_idx",
        "time_start_utc",
        "time_end_utc",
        "split",
        "boundary_status",
        "in_eval_window",
        "quiet_24h_eligible",
        "is_eligible_eval",
        "y_3h_cross50",
        "event_cross_idx",
        "label_lead_to_start_h",
        "label_lead_to_end_h",
        "dst_t",
        "p_logreg_A",
        "p_logreg_B",
        "p_logreg_C",
        "p_gbt_A",
        "p_gbt_B",
        "p_gbt_C",
    ]
    val_cal[pred_cols].to_csv(out_dir / "predictions_val_2022.csv.gz", index=False, compression="gzip")
    test_cal[pred_cols].to_csv(out_dir / "predictions_test_2023_2024.csv.gz", index=False, compression="gzip")

    # Generate publication-grade figures (PDF + 300 DPI PNG)
    LOGGER.info("Generating vector PDF + 300 DPI PNG figures ...")
    fig_manifest = {
        "fig1_pr_roc_calibration": plot_fig1_pr_roc_calibration(test_el, metrics_df, calib_df, fig_dir),
        "fig2_marginal_deltas_bootstrap": plot_fig2_marginal_deltas_bootstrap(
            boot_contrasts_7d_df, boot_contrasts_14d_df, fig_dir
        ),
        "fig3_event_alerts_and_leadtime": plot_fig3_event_alerts_and_leadtime(alert_summary_df, fig_dir),
        "fig4_logreg_coefficients": plot_fig4_logreg_coefficients(logreg_coefs_df, feature_meta_df, fig_dir),
    }

    wall_s = round(time.perf_counter() - t0_wall, 2)
    manifest: dict[str, Any] = {
        "module": "study/risk",
        "package_version": __version__,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_s,
        "scientific_caveat": (
            "Exploratory appendix replay on 2023-2024 (coordinator had previously reviewed 2023-2024 "
            "physics summary statistics). Positive events are rare (50 events / 149 positive 3h windows "
            "out of 15,093 eligible hours). Results are NOT independent prospective confirmation and "
            "MUST NOT be described as real-time operational forecasting."
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", "unset"),
        },
        "inputs": inputs.input_audit,
        "feature_sets": {
            "A_continuous_count": len(MODEL_A_COLS),
            "B_continuous_count": len(MODEL_B_COLS),
            "C_continuous_count": len(MODEL_C_COLS),
            "A_continuous_cols": list(MODEL_A_COLS),
            "B_continuous_cols": list(MODEL_B_COLS),
            "C_continuous_cols": list(MODEL_C_COLS),
            "missingness_policy": "Training-fitted median imputation + unstandardized binary {0,1} missingness mask per continuous feature; z-score standardization applied strictly to continuous features using training eligible rows only.",
        },
        "splits_and_events": feature_audit,
        "frozen_thresholds_val2022_p99": frozen_thresholds,
        "bootstrap_metadata": boot_meta_all,
        "figures": fig_manifest,
    }

    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with (out_dir / "input_hashes.json").open("w", encoding="utf-8") as f:
        json.dump(inputs.input_audit, f, indent=2, ensure_ascii=False)

    LOGGER.info("Pipeline completed in %.2f s.", wall_s)
    return manifest


def mirror_to_evidence(
    *,
    results_dir: Path,
    code_src_root: Path,
    evidence_dir: Path,
) -> None:
    """Copy clean outputs and runnable source archive to evidence/risk/ (no .npz, no .venv, no private paths)."""
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # Copy result files and figures
    for item in sorted(results_dir.iterdir()):
        if item.name.endswith(".npz"):
            continue
        dst = evidence_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Copy clean runnable source package into evidence/risk/code/
    code_dst = evidence_dir / "code"
    if code_dst.exists():
        shutil.rmtree(code_dst)
    code_dst.mkdir(parents=True, exist_ok=True)

    exclude_names = {".venv", ".git", ".pytest_cache", "__pycache__", "results"}
    for item in sorted(code_src_root.iterdir()):
        if item.name in exclude_names or item.name.endswith(".npz"):
            continue
        target = code_dst / item.name
        if item.is_dir():
            shutil.copytree(
                item,
                target,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".venv", "*.npz"),
            )
        else:
            shutil.copy2(item, target)
