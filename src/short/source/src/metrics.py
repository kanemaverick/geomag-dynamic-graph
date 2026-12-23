"""Metrics, per-event statistics, and paired event-level bootstrap intervals.

Explicitly descriptive (no p-values, no statistical significance claims):
held-out test set contains only 11 pressure-pulse events (2015-2017).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261223


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.abs(y_pred - y_true)))


def compute_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    yt = y_true.astype(np.float64) - np.mean(y_true)
    yp = y_pred.astype(np.float64) - np.mean(y_pred)
    denom = float(np.sqrt(np.sum(yt * yt) * np.sum(yp * yp)))
    if denom < 1e-12:
        return float("nan")
    return float(np.clip(np.sum(yt * yp) / denom, -1.0, 1.0))


def paired_event_bootstrap(
    diffs: np.ndarray,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Equal-weight event mean difference and paired event-level percentile bootstrap CI.

    diffs: 1D array of length N_events (e.g. RMSE_A(e) - RMSE_B(e)).
    Negative diff indicates model A has lower RMSE than model B.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_ev = len(arr)
    if n_ev == 0:
        return {
            "n_events": 0,
            "n_improved": 0,
            "equal_weight_mean_diff": float("nan"),
            "boot_ci_low_95": float("nan"),
            "boot_ci_high_95": float("nan"),
            "boot_median": float("nan"),
            "boot_iqr_low": float("nan"),
            "boot_iqr_high": float("nan"),
            "min_event_diff": float("nan"),
            "max_event_diff": float("nan"),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_ev, size=(n_boot, n_ev))
    boot_means = arr[idx].mean(axis=1)
    q025, q25, q50, q75, q975 = np.percentile(boot_means, [2.5, 25.0, 50.0, 75.0, 97.5])
    return {
        "n_events": int(n_ev),
        "n_improved": int(np.sum(arr < 0.0)),
        "equal_weight_mean_diff": float(np.mean(arr)),
        "boot_ci_low_95": float(q025),
        "boot_ci_high_95": float(q975),
        "boot_median": float(q50),
        "boot_iqr_low": float(q25),
        "boot_iqr_high": float(q75),
        "min_event_diff": float(np.min(arr)),
        "max_event_diff": float(np.max(arr)),
    }


def evaluate_predictions_table(
    pred_df: pd.DataFrame,
    event_meta_df: pd.DataFrame,
    seeds: List[int],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute all required metrics tables from unified per-sample predictions DataFrame.

    pred_df columns required:
      model, seed, split, event_id, event_name, year, utc, phase, horizon, y_true, y_pred
    """
    horizons = sorted(pred_df["horizon"].unique().tolist())
    splits = ["val", "test", "train"]
    phases = ["all", "pre_impact", "post_impact"]

    # 1. Per-event metrics (for phase == 'all' and also pre/post)
    per_event_rows = []
    meta_lookup = event_meta_df.set_index("event_id").to_dict(orient="index")

    for (model, seed, split, event_id, horizon), grp in pred_df.groupby(
        ["model", "seed", "split", "event_id", "horizon"], sort=True
    ):
        yt = grp["y_true"].to_numpy(dtype=np.float64)
        yp = grp["y_pred"].to_numpy(dtype=np.float64)
        meta = meta_lookup[int(event_id)]
        n_pre = int((grp["phase"] == "pre_impact").sum())
        n_post = int((grp["phase"] == "post_impact").sum())
        per_event_rows.append(
            {
                "model": model,
                "seed": int(seed),
                "split": split,
                "event_id": int(event_id),
                "event_name": meta["event_name"],
                "year": int(meta["year"]),
                "kind": meta["kind"],
                "deltaP_over_P": float(meta["deltaP_over_P"]),
                "n_samples": int(len(grp)),
                "n_pre": n_pre,
                "n_post": n_post,
                "horizon": int(horizon),
                "rmse": compute_rmse(yt, yp),
                "mae": compute_mae(yt, yp),
            }
        )
    per_event_df = pd.DataFrame(per_event_rows)

    # 2. Metrics by seed (pooled + equal-weight event mean RMSE)
    by_seed_rows = []
    for (model, seed, split, horizon), grp in pred_df.groupby(
        ["model", "seed", "split", "horizon"], sort=True
    ):
        for phase in phases:
            sub = grp if phase == "all" else grp[grp["phase"] == phase]
            if len(sub) == 0:
                continue
            yt = sub["y_true"].to_numpy(dtype=np.float64)
            yp = sub["y_pred"].to_numpy(dtype=np.float64)
            ev_rmses = [
                compute_rmse(eg["y_true"].to_numpy(dtype=np.float64), eg["y_pred"].to_numpy(dtype=np.float64))
                for _, eg in sub.groupby("event_id")
            ]
            by_seed_rows.append(
                {
                    "model": model,
                    "seed": int(seed),
                    "split": split,
                    "phase": phase,
                    "horizon": int(horizon),
                    "n_samples": int(len(sub)),
                    "n_events": int(len(ev_rmses)),
                    "rmse": compute_rmse(yt, yp),
                    "mae": compute_mae(yt, yp),
                    "pearson_r": compute_pearson_r(yt, yp),
                    "event_rmse_mean": float(np.mean(ev_rmses)),
                    "event_rmse_std": float(np.std(ev_rmses, ddof=0)),
                }
            )
    metrics_by_seed_df = pd.DataFrame(by_seed_rows)

    # 3. Metrics summary across seeds
    summary_rows = []
    for (model, split, phase, horizon), grp in metrics_by_seed_df.groupby(
        ["model", "split", "phase", "horizon"], sort=True
    ):
        n_s = int(len(grp))
        summary_rows.append(
            {
                "model": model,
                "split": split,
                "phase": phase,
                "horizon": int(horizon),
                "n_seeds": n_s,
                "n_samples": int(grp["n_samples"].iloc[0]),
                "n_events": int(grp["n_events"].iloc[0]),
                "rmse_mean": float(grp["rmse"].mean()),
                "rmse_std": float(grp["rmse"].std(ddof=0)) if n_s > 1 else 0.0,
                "mae_mean": float(grp["mae"].mean()),
                "mae_std": float(grp["mae"].std(ddof=0)) if n_s > 1 else 0.0,
                "r_mean": float(grp["pearson_r"].mean()),
                "r_std": float(grp["pearson_r"].std(ddof=0)) if n_s > 1 else 0.0,
                "event_rmse_mean": float(grp["event_rmse_mean"].mean()),
                "event_rmse_std_across_seeds": float(grp["event_rmse_mean"].std(ddof=0)) if n_s > 1 else 0.0,
            }
        )
    metrics_summary_df = pd.DataFrame(summary_rows)

    # 4. Per-event pairwise differences (seed-averaged per event + per-seed diffs for dyn-id)
    # Build helper: (model, split, phase, horizon, event_id) -> {seed: rmse}
    ev_rmse_map: Dict[Tuple[str, str, str, int, int], Dict[int, float]] = {}
    ev_support_map: Dict[Tuple[str, str, int], int] = {}

    for (model, seed, split, event_id, horizon), grp in pred_df.groupby(
        ["model", "seed", "split", "event_id", "horizon"], sort=True
    ):
        for phase in phases:
            sub = grp if phase == "all" else grp[grp["phase"] == phase]
            if len(sub) == 0:
                continue
            r_val = compute_rmse(
                sub["y_true"].to_numpy(dtype=np.float64),
                sub["y_pred"].to_numpy(dtype=np.float64),
            )
            key = (model, split, phase, int(horizon), int(event_id))
            ev_rmse_map.setdefault(key, {})[int(seed)] = r_val
            ev_support_map[(split, phase, int(event_id))] = int(len(sub))

    def _mean_ev_rmse(model: str, split: str, phase: str, h: int, ev_id: int) -> float:
        d = ev_rmse_map.get((model, split, phase, h, ev_id), {})
        if not d:
            return float("nan")
        return float(np.mean(list(d.values())))

    diff_rows = []
    for split in ("val", "test"):
        split_ev_ids = sorted(event_meta_df[event_meta_df["split"] == split]["event_id"].tolist())
        for phase in phases:
            for h in horizons:
                for ev_id in split_ev_ids:
                    n_sup = ev_support_map.get((split, phase, ev_id), 0)
                    if n_sup == 0:
                        continue
                    meta = meta_lookup[ev_id]
                    r_id = _mean_ev_rmse("gnn_identity", split, phase, h, ev_id)
                    r_dyn = _mean_ev_rmse("gnn_dynamic", split, phase, h, ev_id)
                    r_knn = _mean_ev_rmse("gnn_magknn", split, phase, h, ev_id)
                    r_shf = _mean_ev_rmse("gnn_shuffled", split, phase, h, ev_id)
                    r_mlp = _mean_ev_rmse("global_mlp", split, phase, h, ev_id)
                    r_per = _mean_ev_rmse("persistence", split, phase, h, ev_id)

                    row = {
                        "split": split,
                        "phase": phase,
                        "horizon": int(h),
                        "event_id": int(ev_id),
                        "event_name": meta["event_name"],
                        "year": int(meta["year"]),
                        "kind": meta["kind"],
                        "deltaP_over_P": float(meta["deltaP_over_P"]),
                        "n_samples": int(n_sup),
                        "rmse_persistence": r_per,
                        "rmse_global_mlp_mean": r_mlp,
                        "rmse_identity_mean": r_id,
                        "rmse_magknn_mean": r_knn,
                        "rmse_shuffled_mean": r_shf,
                        "rmse_dynamic_mean": r_dyn,
                        "diff_dyn_minus_id": r_dyn - r_id,
                        "pct_dyn_minus_id": 100.0 * (r_dyn - r_id) / max(r_id, 1e-12),
                        "diff_dyn_minus_shuf": r_dyn - r_shf,
                        "diff_dyn_minus_knn": r_dyn - r_knn,
                        "diff_knn_minus_id": r_knn - r_id,
                    }
                    # Also record individual seed diffs for dynamic - identity
                    id_seeds = ev_rmse_map.get(("gnn_identity", split, phase, h, ev_id), {})
                    dyn_seeds = ev_rmse_map.get(("gnn_dynamic", split, phase, h, ev_id), {})
                    for s in seeds:
                        if s in id_seeds and s in dyn_seeds:
                            row[f"diff_dyn_minus_id_s{s}"] = dyn_seeds[s] - id_seeds[s]
                        else:
                            row[f"diff_dyn_minus_id_s{s}"] = float("nan")
                    diff_rows.append(row)
    event_diff_df = pd.DataFrame(diff_rows)

    # 5. Paired event-level bootstrap intervals
    comparisons = [
        ("dynamic_minus_identity", "gnn_dynamic", "gnn_identity"),
        ("dynamic_minus_shuffled", "gnn_dynamic", "gnn_shuffled"),
        ("dynamic_minus_magknn", "gnn_dynamic", "gnn_magknn"),
        ("magknn_minus_identity", "gnn_magknn", "gnn_identity"),
        ("shuffled_minus_identity", "gnn_shuffled", "gnn_identity"),
        ("dynamic_minus_global_mlp", "gnn_dynamic", "global_mlp"),
        ("identity_minus_global_mlp", "gnn_identity", "global_mlp"),
        ("dynamic_minus_persistence", "gnn_dynamic", "persistence"),
    ]
    boot_rows = []
    for comp_idx, (comp_name, mod_a, mod_b) in enumerate(comparisons):
        for split in ("val", "test"):
            split_ev_ids = sorted(event_meta_df[event_meta_df["split"] == split]["event_id"].tolist())
            for phase in phases:
                for h in horizons:
                    diffs = []
                    for ev_id in split_ev_ids:
                        ra = _mean_ev_rmse(mod_a, split, phase, h, ev_id)
                        rb = _mean_ev_rmse(mod_b, split, phase, h, ev_id)
                        if np.isfinite(ra) and np.isfinite(rb):
                            diffs.append(ra - rb)
                    if not diffs:
                        continue
                    stats = paired_event_bootstrap(
                        np.array(diffs, dtype=np.float64),
                        n_boot=BOOTSTRAP_RESAMPLES,
                        seed=BOOTSTRAP_SEED + comp_idx * 100 + h,
                    )
                    boot_rows.append(
                        {
                            "comparison": comp_name,
                            "model_a": mod_a,
                            "model_b": mod_b,
                            "split": split,
                            "phase": phase,
                            "horizon": int(h),
                            **stats,
                            "n_bootstrap": BOOTSTRAP_RESAMPLES,
                            "bootstrap_seed": BOOTSTRAP_SEED + comp_idx * 100 + h,
                        }
                    )
    bootstrap_df = pd.DataFrame(boot_rows)

    return per_event_df, metrics_by_seed_df, metrics_summary_df, event_diff_df, bootstrap_df
