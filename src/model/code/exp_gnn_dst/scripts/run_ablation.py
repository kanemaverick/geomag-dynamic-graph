#!/usr/bin/env python3
"""Frozen Final Ablation & Evaluation Runner (Test set 2023-2024, >= 3 identical seeds).

Runs ALL required models:
  - persistence
  - ridge_dst_sw
  - mlp_dst_sw
  - nograph_station_gru
  - gnn_identity     (A = I, strictly matched params/inputs/training)
  - gnn_static_geo   (A = A_geo, strictly matched params/inputs/training)
  - gnn_dynamic_perm (A = P A_obs P^T edge-only perm, strictly matched params/inputs/training)
  - gnn_dynamic_obs  (A = A_obs, strictly matched params/inputs/training)
Optional extra graph control (--also-dense-r0): also trains gnn_dynamic_obs_r0 if main graph differs.

Outputs (under outputs/final_test/):
  - predictions_test.csv.gz (per-hour, per-model, per-seed predictions + observations + UTC timestamps)
  - metrics_per_seed.csv & metrics_summary.csv (RMSE, MAE, r, Skill per horizon + 3h mean)
  - bootstrap_paired_ci.json & bootstrap_paired_ci.csv (paired block-bootstrap 95% CI on h=1,2,3 & mean3)
  - swap_graph_sensitivity.json (trained gnn_dynamic_obs evaluated under swapped A on identical test samples)
  - may2024_underestimation.csv & may2024_underestimation.json
  - event_warnings.csv & event_warnings.json (-50 / -100 nT first-crossing pre-1h, pre-3h-exact, pre-1..3h)
  - metadata.json (params, training protocol, seeds, data metadata, library versions)
  - figures/*.{pdf,png}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch

from src.config import ExperimentConfig
from src.dataset import (
    GeomagWindowDataset,
    compute_dynamic_corr_adj_batch,
    load_hourly_npz,
    prepare_dataset,
)
from src.evaluate import (
    compute_metrics,
    evaluate_event_warnings,
    evaluate_may2024_storm,
    make_ex_window_mask,
    paired_block_bootstrap,
    single_model_block_bootstrap,
)
from src.plotting import (
    plot_autoresearch_trajectory,
    plot_event_warnings,
    plot_may2024_storm,
    plot_model_comparison,
)
from src.train import (
    ALL_MODEL_NAMES,
    GNN_MODES,
    configure_resources,
    evaluate_swap_graph_sensitivity,
    get_device,
    train_single_model,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_missingness_and_station_audit(raw: Dict[str, np.ndarray], data) -> Dict[str, object]:
    """Audit per-split and per-year (2023/2024) available station counts and variable missingness."""
    time_h = raw["time"].astype("datetime64[h]")
    years = pd.to_datetime(time_h).year.to_numpy()
    B = raw["B"]  # (T, N, 3)
    valid_B = np.isfinite(B[:, :, 0]) & np.isfinite(B[:, :, 1]) & np.isfinite(B[:, :, 2])  # (T, N)

    def _summarize_slice(mask: np.ndarray) -> Dict[str, object]:
        sub_B = valid_B[mask]
        active_per_hr = sub_B.sum(axis=1)
        cov_per_station = sub_B.mean(axis=0)
        return {
            "n_hours": int(mask.sum()),
            "b_finite_pct": float(100.0 * sub_B.mean()),
            "dst_finite_pct": float(100.0 * np.isfinite(raw["dst"][mask]).mean()),
            "bz_finite_pct": float(100.0 * np.isfinite(raw["bz"][mask]).mean()),
            "speed_finite_pct": float(100.0 * np.isfinite(raw["speed"][mask]).mean()),
            "density_finite_pct": float(100.0 * np.isfinite(raw["density"][mask]).mean()),
            "pressure_finite_pct": float(100.0 * np.isfinite(raw["pressure"][mask]).mean()),
            "active_stations_per_hour_mean": float(active_per_hr.mean()),
            "active_stations_per_hour_median": float(np.median(active_per_hr)),
            "active_stations_per_hour_min": int(active_per_hr.min()),
            "active_stations_per_hour_max": int(active_per_hr.max()),
            "stations_any_data": int((cov_per_station > 0.0).sum()),
            "stations_ge_50pct": int((cov_per_station >= 0.50).sum()),
            "stations_ge_90pct": int((cov_per_station >= 0.90).sum()),
        }

    periods = {
        "overall": np.ones(len(time_h), dtype=bool),
        "train_2012_2021": (years >= 2012) & (years <= 2021),
        "val_2022": years == 2022,
        "test_2023_2024": (years >= 2023) & (years <= 2024),
        "year_2023": years == 2023,
        "year_2024": years == 2024,
    }
    audit = {}
    for name, m in periods.items():
        if np.any(m):
            audit[name] = _summarize_slice(m)
    return audit


def _compute_test_graph_density(data, cfg: ExperimentConfig) -> np.ndarray:
    """Compute hourly active positive edge density on the test split for storm case-study visualization."""
    ds = GeomagWindowDataset(data, "test", cfg)
    densities = np.zeros(len(ds), dtype=np.float32)
    bs = 256
    for start in range(0, len(ds), bs):
        end = min(len(ds), start + bs)
        h_win = torch.stack([ds[i]["h_win"] for i in range(start, end)])
        adj, valid = compute_dynamic_corr_adj_batch(
            h_win,
            min_overlap=cfg.graph_min_overlap,
            corr_threshold=cfg.graph_corr_threshold,
            threshold_mode=cfg.graph_threshold_mode,
            corr_power=cfg.graph_corr_power,
            topk=cfg.graph_topk,
        )
        n_valid = valid.sum(dim=1)
        possible = torch.clamp(n_valid * (n_valid - 1.0), min=1.0)
        active = (adj > 0.0).to(torch.float32).sum(dim=(1, 2))
        densities[start:end] = (active / possible).numpy()
    return densities


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen final multi-seed ablation & test evaluation")
    parser.add_argument("--data", type=str, default="../../data/hourly.npz")
    parser.add_argument("--out-dir", type=str, default="outputs/final_test")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--block-len", type=int, default=48)
    parser.add_argument("--autoresearch-tsv", type=str, default=None, help="Optional TSV for Fig 4")
    args = parser.parse_args()

    cfg = ExperimentConfig()
    if args.seeds is not None:
        cfg.test_seeds = tuple(args.seeds)
    if args.epochs is not None:
        cfg.epochs = args.epochs

    configure_resources(cfg.num_threads)
    device = get_device(args.device)

    data_path = (EXP_ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    out_dir = (EXP_ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    t_global0 = time.perf_counter()
    raw, meta = load_hourly_npz(data_path)
    data = prepare_dataset(raw, meta, cfg)

    test_idx = data.split_indices["test"]
    test_times = data.time[test_idx]
    test_obs_t = data.dst[test_idx]
    test_y = data.dst[test_idx[:, None] + np.array([1, 2, 3])[None, :]]
    pers_test = np.repeat(test_obs_t[:, None], 3, axis=1)

    print(
        f"[final_test] device={device} | train={len(data.split_indices['train'])} "
        f"val={len(data.split_indices['val'])} test={len(test_idx)} | seeds={cfg.test_seeds}",
        flush=True,
    )

    per_seed_rows: List[dict] = []
    pred_rows_dfs: List[pd.DataFrame] = []
    preds_by_model_seed: Dict[str, Dict[int, np.ndarray]] = {m: {} for m in ALL_MODEL_NAMES}
    param_counts: Dict[str, int] = {}
    swap_sensitivity_by_seed: Dict[str, dict] = {}
    extra_model_info: Dict[str, dict] = {}

    time_iso = pd.to_datetime(test_times).strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()

    for model_name in ALL_MODEL_NAMES:
        for seed in cfg.test_seeds:
            keep_sd = (model_name == "gnn_dynamic_obs")
            res = train_single_model(
                model_name=model_name,
                data=data,
                cfg=cfg,
                seed=seed,
                device=device,
                eval_test=True,
                keep_state_dict=keep_sd,
            )
            param_counts[model_name] = res.num_params
            if res.extra:
                extra_model_info[f"{model_name}_seed{seed}"] = res.extra

            test_pred = res.test_pred
            assert test_pred is not None and test_pred.shape == test_y.shape
            assert np.all(np.isfinite(test_pred)), f"Non-finite test predictions in {model_name} seed {seed}"
            preds_by_model_seed[model_name][seed] = test_pred

            m_test = compute_metrics(test_pred, test_y, pers_test)
            row = {
                "model": model_name,
                "seed": seed,
                "num_params": res.num_params,
                "best_epoch": res.best_epoch,
                "val_rmse_mean3": res.best_val_mean_rmse,
                "train_seconds": res.train_seconds,
                **m_test,
            }
            per_seed_rows.append(row)
            print(
                f"  {model_name:20s} seed={seed:3d} params={res.num_params:6d} "
                f"val_m3={res.best_val_mean_rmse:6.3f} test_m3={m_test['rmse_mean3']:6.3f} "
                f"(h1={m_test['rmse_h1']:.3f} h2={m_test['rmse_h2']:.3f} h3={m_test['rmse_h3']:.3f}) "
                f"[{res.train_seconds:.1f}s]",
                flush=True,
            )

            if keep_sd and res.state_dict is not None:
                swap_sensitivity_by_seed[str(seed)] = evaluate_swap_graph_sensitivity(
                    state_dict=res.state_dict,
                    data=data,
                    split="test",
                    cfg=cfg,
                    seed=seed,
                    device=device,
                )

            pred_rows_dfs.append(
                pd.DataFrame(
                    {
                        "time_utc": time_iso,
                        "obs_t": test_obs_t,
                        "obs_h1": test_y[:, 0],
                        "obs_h2": test_y[:, 1],
                        "obs_h3": test_y[:, 2],
                        "model": model_name,
                        "seed": seed,
                        "pred_h1": test_pred[:, 0],
                        "pred_h2": test_pred[:, 1],
                        "pred_h3": test_pred[:, 2],
                    }
                )
            )

    # Strict parameter-count verification across the 4 controlled GNN variants
    gnn_param_set = {param_counts[m] for m in GNN_MODES}
    assert len(gnn_param_set) == 1, f"Controlled GNN variants have unequal parameter counts: {param_counts}"

    # 1. Save per-hour, per-model, per-seed predictions csv.gz
    full_pred_df = pd.concat(pred_rows_dfs, ignore_index=True)
    full_pred_df.to_csv(out_dir / "predictions_test.csv.gz", index=False, compression="gzip")

    # 2. Save per-seed and aggregated summary metrics
    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(out_dir / "metrics_per_seed.csv", index=False)

    # Seed-mean prediction per model (ensemble across identical seeds) + seed-averaged summary table
    mean_preds_by_model: Dict[str, np.ndarray] = {}
    summary_rows: List[dict] = []
    single_boot_ci: Dict[str, dict] = {}
    for model_name in ALL_MODEL_NAMES:
        sub = per_seed_df[per_seed_df["model"] == model_name]
        stack = np.stack([preds_by_model_seed[model_name][s] for s in cfg.test_seeds], axis=0)
        ens_pred = np.mean(stack, axis=0)
        mean_preds_by_model[model_name] = ens_pred
        ens_m = compute_metrics(ens_pred, test_y, pers_test)
        ci = single_model_block_bootstrap(ens_pred, test_y, block_len=args.block_len, n_boot=args.n_boot)
        single_boot_ci[model_name] = ci

        summary_rows.append(
            {
                "model": model_name,
                "num_params": int(param_counts[model_name]),
                "n_seeds": len(cfg.test_seeds),
                "rmse_h1_mean": float(sub["rmse_h1"].mean()),
                "rmse_h1_std": float(sub["rmse_h1"].std(ddof=0)),
                "rmse_h2_mean": float(sub["rmse_h2"].mean()),
                "rmse_h2_std": float(sub["rmse_h2"].std(ddof=0)),
                "rmse_h3_mean": float(sub["rmse_h3"].mean()),
                "rmse_h3_std": float(sub["rmse_h3"].std(ddof=0)),
                "rmse_mean3_mean": float(sub["rmse_mean3"].mean()),
                "rmse_mean3_std": float(sub["rmse_mean3"].std(ddof=0)),
                "mae_mean3_mean": float(sub["mae_mean3"].mean()),
                "r_mean3_mean": float(sub["r_mean3"].mean()),
                "skill_mse_mean3_mean": float(sub["skill_mse_mean3"].mean()),
                "skill_rmse_mean3_mean": float(sub["skill_rmse_mean3"].mean()),
                "ens_rmse_h1": ens_m["rmse_h1"],
                "ens_rmse_h2": ens_m["rmse_h2"],
                "ens_rmse_h3": ens_m["rmse_h3"],
                "ens_rmse_mean3": ens_m["rmse_mean3"],
                "ens_rmse_mean3_ci95_lo": ci["mean3"]["ci95_lo"],
                "ens_rmse_mean3_ci95_hi": ci["mean3"]["ci95_hi"],
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "metrics_summary.csv", index=False)

    # 3. Paired contiguous time-block bootstrap CIs (gnn_dynamic_obs vs every baseline & control)
    bootstrap_pairs: Dict[str, dict] = {}
    boot_rows: List[dict] = []
    ref_model = "gnn_dynamic_obs"
    for other in ALL_MODEL_NAMES:
        if other == ref_model:
            continue
        pair_key = f"{ref_model}_vs_{other}"
        # Paired on seed-ensemble predictions
        res_ens = paired_block_bootstrap(
            mean_preds_by_model[ref_model],
            mean_preds_by_model[other],
            test_y,
            block_len=args.block_len,
            n_boot=args.n_boot,
        )
        bootstrap_pairs[pair_key] = res_ens
        for hk in ("h1", "h2", "h3", "mean3"):
            boot_rows.append({"comparison": pair_key, "eval_type": "seed_ensemble", "horizon": hk, **res_ens[hk]})

        # Also per-seed paired bootstrap (seed 42 / 123 / 456 individually)
        for s in cfg.test_seeds:
            res_s = paired_block_bootstrap(
                preds_by_model_seed[ref_model][s],
                preds_by_model_seed[other][s],
                test_y,
                block_len=args.block_len,
                n_boot=min(args.n_boot, 1000),
            )
            boot_rows.append({"comparison": pair_key, "eval_type": f"seed_{s}", "horizon": "mean3", **res_s["mean3"]})

    (out_dir / "bootstrap_paired_ci.json").write_text(
        json.dumps({"single_model": single_boot_ci, "paired": bootstrap_pairs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame(boot_rows).to_csv(out_dir / "bootstrap_paired_ci.csv", index=False)

    # 4. Save graph-swap sensitivity diagnostic
    (out_dir / "swap_graph_sensitivity.json").write_text(
        json.dumps(swap_sensitivity_by_seed, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. May 2024 Superstorm minimum underestimation
    may2024_all: Dict[str, object] = {}
    may2024_rows: List[dict] = []
    for model_name in ALL_MODEL_NAMES:
        m_ens = evaluate_may2024_storm(test_times, mean_preds_by_model[model_name], test_y)
        may2024_all[model_name] = m_ens
        if m_ens is not None:
            for hk, vals in m_ens.items():
                may2024_rows.append({"model": model_name, "seed": "ensemble", "horizon": hk, **vals})
            for s in cfg.test_seeds:
                ms = evaluate_may2024_storm(test_times, preds_by_model_seed[model_name][s], test_y)
                if ms is not None:
                    for hk, vals in ms.items():
                        may2024_rows.append({"model": model_name, "seed": str(s), "horizon": hk, **vals})
    (out_dir / "may2024_underestimation.json").write_text(
        json.dumps(may2024_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if may2024_rows:
        pd.DataFrame(may2024_rows).to_csv(out_dir / "may2024_underestimation.csv", index=False)

    # 5b. Sensitivity analysis excluding 2024-05-09..2024-05-14 UTC inclusive (recompute ONLY, zero retuning!)
    ex_mask = make_ex_window_mask(test_times, "2024-05-09T00", "2024-05-14T23", cfg.horizons)
    if np.any(ex_mask) and np.any(~ex_mask):
        ex_y = test_y[ex_mask]
        ex_pers = pers_test[ex_mask]
        ex_summary_rows: List[dict] = []
        ex_boot_pairs: Dict[str, dict] = {}
        ex_boot_rows: List[dict] = []
        for model_name in ALL_MODEL_NAMES:
            ex_seed_ms = [
                compute_metrics(preds_by_model_seed[model_name][s][ex_mask], ex_y, ex_pers)
                for s in cfg.test_seeds
            ]
            ens_ex = compute_metrics(mean_preds_by_model[model_name][ex_mask], ex_y, ex_pers)
            ci_ex = single_model_block_bootstrap(
                mean_preds_by_model[model_name][ex_mask], ex_y, block_len=args.block_len, n_boot=args.n_boot
            )
            ex_summary_rows.append(
                {
                    "model": model_name,
                    "n_samples_ex_may2024": int(np.sum(ex_mask)),
                    "n_samples_removed": int(np.sum(~ex_mask)),
                    "rmse_h1_mean": float(np.mean([m["rmse_h1"] for m in ex_seed_ms])),
                    "rmse_h1_std": float(np.std([m["rmse_h1"] for m in ex_seed_ms])),
                    "rmse_h2_mean": float(np.mean([m["rmse_h2"] for m in ex_seed_ms])),
                    "rmse_h2_std": float(np.std([m["rmse_h2"] for m in ex_seed_ms])),
                    "rmse_h3_mean": float(np.mean([m["rmse_h3"] for m in ex_seed_ms])),
                    "rmse_h3_std": float(np.std([m["rmse_h3"] for m in ex_seed_ms])),
                    "rmse_mean3_mean": float(np.mean([m["rmse_mean3"] for m in ex_seed_ms])),
                    "rmse_mean3_std": float(np.std([m["rmse_mean3"] for m in ex_seed_ms])),
                    "mae_mean3_mean": float(np.mean([m["mae_mean3"] for m in ex_seed_ms])),
                    "r_mean3_mean": float(np.mean([m["r_mean3"] for m in ex_seed_ms])),
                    "skill_mse_mean3_mean": float(np.mean([m["skill_mse_mean3"] for m in ex_seed_ms])),
                    "ens_rmse_mean3": ens_ex["rmse_mean3"],
                    "ens_rmse_mean3_ci95_lo": ci_ex["mean3"]["ci95_lo"],
                    "ens_rmse_mean3_ci95_hi": ci_ex["mean3"]["ci95_hi"],
                }
            )
        pd.DataFrame(ex_summary_rows).to_csv(out_dir / "metrics_ex_may2024.csv", index=False)

        for other in ALL_MODEL_NAMES:
            if other == ref_model:
                continue
            pair_key = f"{ref_model}_vs_{other}"
            res_ex = paired_block_bootstrap(
                mean_preds_by_model[ref_model][ex_mask],
                mean_preds_by_model[other][ex_mask],
                ex_y,
                block_len=args.block_len,
                n_boot=args.n_boot,
            )
            ex_boot_pairs[pair_key] = res_ex
            for hk in ("h1", "h2", "h3", "mean3"):
                ex_boot_rows.append({"comparison": pair_key, "horizon": hk, **res_ex[hk]})
        (out_dir / "bootstrap_ex_may2024.json").write_text(
            json.dumps(ex_boot_pairs, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        pd.DataFrame(ex_boot_rows).to_csv(out_dir / "bootstrap_ex_may2024.csv", index=False)

    # 5c. Per-year breakdown for 2023 vs 2024 (objective metrics + available station counts + missingness audit)
    test_years = pd.to_datetime(test_times).year.to_numpy()
    year_rows: List[dict] = []
    for yr in (2023, 2024):
        ymask = test_years == yr
        if not np.any(ymask):
            continue
        yy = test_y[ymask]
        yp = pers_test[ymask]
        for model_name in ALL_MODEL_NAMES:
            y_seed_ms = [compute_metrics(preds_by_model_seed[model_name][s][ymask], yy, yp) for s in cfg.test_seeds]
            y_ens = compute_metrics(mean_preds_by_model[model_name][ymask], yy, yp)
            year_rows.append(
                {
                    "year": int(yr),
                    "model": model_name,
                    "n_samples": int(ymask.sum()),
                    "rmse_h1_mean": float(np.mean([m["rmse_h1"] for m in y_seed_ms])),
                    "rmse_h1_std": float(np.std([m["rmse_h1"] for m in y_seed_ms])),
                    "rmse_h2_mean": float(np.mean([m["rmse_h2"] for m in y_seed_ms])),
                    "rmse_h2_std": float(np.std([m["rmse_h2"] for m in y_seed_ms])),
                    "rmse_h3_mean": float(np.mean([m["rmse_h3"] for m in y_seed_ms])),
                    "rmse_h3_std": float(np.std([m["rmse_h3"] for m in y_seed_ms])),
                    "rmse_mean3_mean": float(np.mean([m["rmse_mean3"] for m in y_seed_ms])),
                    "rmse_mean3_std": float(np.std([m["rmse_mean3"] for m in y_seed_ms])),
                    "mae_mean3_mean": float(np.mean([m["mae_mean3"] for m in y_seed_ms])),
                    "r_mean3_mean": float(np.mean([m["r_mean3"] for m in y_seed_ms])),
                    "skill_mse_mean3_mean": float(np.mean([m["skill_mse_mean3"] for m in y_seed_ms])),
                    "skill_rmse_mean3_mean": float(np.mean([m["skill_rmse_mean3"] for m in y_seed_ms])),
                    "ens_rmse_mean3": y_ens["rmse_mean3"],
                }
            )
    if year_rows:
        pd.DataFrame(year_rows).to_csv(out_dir / "metrics_by_year_2023_2024.csv", index=False)

    missing_audit = _compute_missingness_and_station_audit(raw, data)
    (out_dir / "missingness_audit.json").write_text(
        json.dumps(missing_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 6. Event-level first-crossing threshold warnings (-50 nT & -100 nT)
    # Use full test period [test_start, end] so zero unmasked events are ever silently dropped!
    test_period_start = cfg.test_start if (data.time[0] < np.datetime64(cfg.test_start, "h") <= data.time[-1]) else None
    test_period_end = str(data.time[-1]) if test_period_start is not None else None
    warning_json: List[dict] = []
    warning_rows: List[dict] = []
    for thr in (-50.0, -100.0):
        for mode in ("pre_1h", "pre_3h_exact", "pre_upto_3h"):
            for model_name in ALL_MODEL_NAMES:
                w = evaluate_event_warnings(
                    full_time=data.time,
                    full_dst=data.dst,
                    eval_issue_indices=test_idx,
                    pred=mean_preds_by_model[model_name],
                    threshold=thr,
                    mode=mode,
                    period_start=test_period_start,
                    period_end=test_period_end,
                )
                w_entry = {"model": model_name, "seed": "ensemble", **w}
                warning_json.append(w_entry)
                warning_rows.append({k: v for k, v in w_entry.items() if k not in ("events", "exclusion_reasons")})

                # Also per-seed warning rows for dispersion transparency
                for s in cfg.test_seeds:
                    ws = evaluate_event_warnings(
                        full_time=data.time,
                        full_dst=data.dst,
                        eval_issue_indices=test_idx,
                        pred=preds_by_model_seed[model_name][s],
                        threshold=thr,
                        mode=mode,
                        period_start=test_period_start,
                        period_end=test_period_end,
                    )
                    warning_rows.append(
                        {
                            "model": model_name,
                            "seed": str(s),
                            **{k: v for k, v in ws.items() if k not in ("events", "exclusion_reasons")},
                        }
                    )

    (out_dir / "event_warnings.json").write_text(
        json.dumps(warning_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    warning_df = pd.DataFrame(warning_rows)
    warning_df.to_csv(out_dir / "event_warnings.csv", index=False)

    # 7. Figures (PDF + PNG)
    saved_figs: List[str] = []
    saved_figs += plot_model_comparison(summary_df, bootstrap_pairs, fig_dir)
    graph_density = _compute_test_graph_density(data, cfg)
    saved_figs += plot_may2024_storm(
        times_issue=test_times,
        obs_h1=test_y[:, 0],
        obs_h3=test_y[:, 2],
        preds_by_model=mean_preds_by_model,
        bz_full=data.bz,
        speed_full=data.speed,
        full_time=data.time,
        graph_density_series=graph_density,
        out_dir=fig_dir,
    )
    ens_warn_df = warning_df[warning_df["seed"] == "ensemble"]
    saved_figs += plot_event_warnings(ens_warn_df, fig_dir)
    if args.autoresearch_tsv:
        tsv_p = (EXP_ROOT / args.autoresearch_tsv).resolve() if not Path(args.autoresearch_tsv).is_absolute() else Path(args.autoresearch_tsv)
        saved_figs += plot_autoresearch_trajectory(tsv_p, fig_dir)

    # 8. Metadata & provenance (strictly relative paths — no local absolute paths!)
    saved_figs_rel = [str(Path(p).relative_to(out_dir)) for p in saved_figs]
    data_sha256 = _sha256_file(data_path)
    metadata = {
        "config": cfg.to_dict(),
        "data_filename": data_path.name,
        "data_sha256": data_sha256,
        "data_meta": meta,
        "station_codes": data.codes.tolist(),
        "split_counts": {k: int(len(v)) for k, v in data.split_indices.items()},
        "split_time_ranges": {
            k: [str(data.time[v[0]]), str(data.time[v[-1]])] if len(v) > 0 else []
            for k, v in data.split_indices.items()
        },
        "isolation_hours": int(data.isolation_hours),
        "param_counts": param_counts,
        "extra_model_info": extra_model_info,
        "missingness_audit_summary": missing_audit,
        "total_runtime_seconds": float(time.perf_counter() - t_global0),
        "environment": {
            "python": platform.python_version(),
            "device": str(device),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "saved_figures": saved_figs_rel,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[final_test] DONE in {metadata['total_runtime_seconds']:.1f}s -> {out_dir.name} (sha256={data_sha256[:12]}...)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
