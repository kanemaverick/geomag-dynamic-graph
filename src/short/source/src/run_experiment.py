"""Main reproducible training and evaluation entry point for short-term SYM-H GNN experiment.

Supports reading either main.zip directly or an extracted directory containing event_01..event_37.
Respects strict thread cap (--threads 2), deterministic seeding, validation-only early stopping,
and single-pass frozen test evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .data_io import (
    EXPECTED_MAIN_ZIP_SHA256,
    load_all_events,
    load_event_times_audit,
    sha256_file,
)
from .dataset import (
    HORIZONS,
    MAX_NODES,
    RawCausalWindow,
    build_raw_windows,
    build_shuffled_adjacency_batch,
    encode_window_tensors,
    fit_causal_scaler,
)
from .metrics import evaluate_predictions_table
from .models import (
    GlobalMLP,
    StationGNN,
    count_parameters,
    fit_global_ridge,
    predict_global_ridge,
)

BJ_TZ = timezone(timedelta(hours=8))


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def get_rss_mb() -> float:
    try:
        import psutil  # type: ignore

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        try:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS reports bytes, Linux reports KiB
            if sys.platform == "darwin":
                return float(ru) / (1024.0 * 1024.0)
            return float(ru) / 1024.0
        except Exception:
            return float("nan")


def stack_split_tensors(
    windows: List[RawCausalWindow],
    encoded: List[Dict[str, np.ndarray]],
) -> Dict[str, np.ndarray]:
    return {
        "node_seq": np.stack([e["node_seq"] for e in encoded], axis=0),
        "node_coord": np.stack([e["node_coord"] for e in encoded], axis=0),
        "node_mask": np.stack([e["node_mask"] for e in encoded], axis=0),
        "global_seq": np.stack([e["global_seq"] for e in encoded], axis=0),
        "symh_t": np.array([e["symh_t"] for e in encoded], dtype=np.float32),
        "targets": np.stack([e["targets"] for e in encoded], axis=0),
        "W_dynamic": np.stack([e["W_dynamic"] for e in encoded], axis=0),
        "A_identity": np.stack([e["A_identity"] for e in encoded], axis=0),
        "A_magknn": np.stack([e["A_magknn"] for e in encoded], axis=0),
        "A_dynamic": np.stack([e["A_dynamic"] for e in encoded], axis=0),
        "n_active": np.array([e["n_active"] for e in encoded], dtype=np.int32),
        "n_edges_dynamic": np.array([e["n_edges_dynamic"] for e in encoded], dtype=np.int32),
        "n_edges_magknn": np.array([e["n_edges_magknn"] for e in encoded], dtype=np.int32),
        "event_id": np.array([w.event_id for w in windows], dtype=np.int32),
        "k_idx": np.array([w.k_idx for w in windows], dtype=np.int32),
    }


def train_one_neural_model(
    model_name: str,
    seed: int,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    adj_train: np.ndarray,
    adj_val: np.ndarray,
    max_epochs: int = 150,
    patience: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.15,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Train one lightweight model with validation-only early stopping."""
    set_all_seeds(seed)
    t_start = time.perf_counter()

    if model_name == "global_mlp":
        model: nn.Module = GlobalMLP(global_in_dim=15, hidden_dim=24, dropout=dropout)
    else:
        model = StationGNN(
            node_seq_dim=4,
            node_coord_dim=4,
            global_in_dim=15,
            node_conv_dim=16,
            hidden_dim=24,
            num_mp_layers=2,
            dropout=dropout,
        )

    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    ds_tr = TensorDataset(
        torch.from_numpy(train_data["node_seq"]),
        torch.from_numpy(train_data["node_coord"]),
        torch.from_numpy(train_data["node_mask"]),
        torch.from_numpy(adj_train),
        torch.from_numpy(train_data["global_seq"]),
        torch.from_numpy(train_data["symh_t"]),
        torch.from_numpy(train_data["targets"]),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    # Full validation tensors (241 samples fits effortlessly in RAM)
    va_ns = torch.from_numpy(val_data["node_seq"])
    va_nc = torch.from_numpy(val_data["node_coord"])
    va_nm = torch.from_numpy(val_data["node_mask"])
    va_adj = torch.from_numpy(adj_val)
    va_gs = torch.from_numpy(val_data["global_seq"])
    va_st = torch.from_numpy(val_data["symh_t"])
    va_y = torch.from_numpy(val_data["targets"])

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    epochs_run = 0

    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for b_ns, b_nc, b_nm, b_adj, b_gs, b_st, b_y in loader_tr:
            optimizer.zero_grad()
            pred = model(b_ns, b_nc, b_nm, b_adj, b_gs, b_st)
            loss = criterion(pred, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(b_y)
            tr_n += len(b_y)

        model.eval()
        with torch.no_grad():
            pred_va = model(va_ns, va_nc, va_nm, va_adj, va_gs, va_st)
            val_loss = float(criterion(pred_va, va_y).item())

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    elapsed = time.perf_counter() - t_start

    info = {
        "model": model_name,
        "seed": seed,
        "n_params": n_params,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_loss,
        "best_val_rmse_overall": float(np.sqrt(best_val_loss)),
        "train_seconds": round(elapsed, 3),
    }
    return model, info


@torch.no_grad()
def predict_neural(
    model: nn.Module, data: Dict[str, np.ndarray], adj: np.ndarray
) -> np.ndarray:
    model.eval()
    pred = model(
        torch.from_numpy(data["node_seq"]),
        torch.from_numpy(data["node_coord"]),
        torch.from_numpy(data["node_mask"]),
        torch.from_numpy(adj),
        torch.from_numpy(data["global_seq"]),
        torch.from_numpy(data["symh_t"]),
    )
    return pred.cpu().numpy().astype(np.float64)


def run_all(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print(f"=== Short-Term SYM-H GNN Experiment ===")
    print(f"Start time (UTC): {datetime.now(timezone.utc).isoformat()}")
    print(f"Start time (CST/BJ): {datetime.now(BJ_TZ).isoformat()}")
    print(f"Host: {platform.node()} | OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | NumPy: {np.__version__} | Pandas: {pd.__version__}")
    print(f"Threads: {args.threads} | CODEX_MEMORY_CLASS={os.environ.get('CODEX_MEMORY_CLASS', 'unset')} | RSS={get_rss_mb():.1f} MB (cap: 2048 MB)")
    rss_now = get_rss_mb()
    if np.isfinite(rss_now) and rss_now > 2048.0:
        raise MemoryError(f"RSS {rss_now:.1f} MB exceeded 2048 MB cap")
    print(f"Data source: {args.data_source}")
    print(f"Seeds: {args.seeds}")

    # 1. Load events (read-only; NEVER touches event-times.csv)
    events, clean_ack = load_all_events(args.data_source)
    print(f"Loaded {len(events)} events strictly on UTC common minutes.")

    # Load event-times.csv ONLY for post-hoc audit & pre/post stratification
    ev_audit = load_event_times_audit(args.event_times_csv)

    # 2. Extract strictly causal windows
    all_windows = build_raw_windows(events)
    split_windows = {
        s: [w for w in all_windows if w.split == s] for s in ("train", "val", "test")
    }
    print(
        "Causal windows built: "
        + ", ".join(f"{s}={len(split_windows[s])}" for s in ("train", "val", "test"))
        + f" (total={len(all_windows)})"
    )

    # Station count audit across splits
    station_stats = {}
    for s in ("train", "val", "test"):
        cnts = [len(w.active_stations) for w in split_windows[s]]
        station_stats[s] = {
            "min": int(min(cnts)),
            "median": float(np.median(cnts)),
            "mean": float(np.mean(cnts)),
            "max": int(max(cnts)),
        }
    all_cnts = [len(w.active_stations) for w in all_windows]
    station_stats["all"] = {
        "min": int(min(all_cnts)),
        "median": float(np.median(all_cnts)),
        "mean": float(np.mean(all_cnts)),
        "max": int(max(all_cnts)),
    }
    print(f"Active stations per window (causal, <= {MAX_NODES}): {station_stats}")

    # 3. Fit scaler STRICTLY on training windows
    scaler = fit_causal_scaler(split_windows["train"])

    # Encode all splits using training-only scaler
    split_encoded = {
        s: [encode_window_tensors(w, scaler, max_nodes=MAX_NODES) for w in split_windows[s]]
        for s in ("train", "val", "test")
    }
    split_data = {
        s: stack_split_tensors(split_windows[s], split_encoded[s])
        for s in ("train", "val", "test")
    }

    # Graph density audit
    graph_stats = {}
    for gkey in ("n_edges_dynamic", "n_edges_magknn"):
        vals = np.concatenate([split_data[s][gkey] for s in ("train", "val", "test")])
        n_act = np.concatenate([split_data[s]["n_active"] for s in ("train", "val", "test")])
        avg_deg = 2.0 * vals / np.maximum(n_act, 1)
        graph_stats[gkey] = {
            "edges_min": int(vals.min()),
            "edges_median": float(np.median(vals)),
            "edges_mean": float(vals.mean()),
            "edges_max": int(vals.max()),
            "avg_deg_min": float(avg_deg.min()),
            "avg_deg_median": float(np.median(avg_deg)),
            "avg_deg_mean": float(avg_deg.mean()),
            "avg_deg_max": float(avg_deg.max()),
        }
    print(f"Graph density summary: {json.dumps(graph_stats)}")

    # Build event metadata table for post-hoc evaluation
    event_meta_rows = []
    for ev in events:
        au = ev_audit[ev.event_id]
        ev_wins = [w for w in all_windows if w.event_id == ev.event_id]
        n_pre = sum(1 for w in ev_wins if w.utc < au.t0_utc)
        n_post = sum(1 for w in ev_wins if w.utc >= au.t0_utc)
        event_meta_rows.append(
            {
                "event_id": ev.event_id,
                "event_name": ev.event_name,
                "split": ev.split,
                "year": ev.year,
                "common_minutes": len(ev.timestamps),
                "gm_minutes": ev.gm_total_minutes,
                "omni_minutes": ev.omni_total_minutes,
                "n_valid_windows": len(ev_wins),
                "n_pre": n_pre,
                "n_post": n_post,
                "t0_table1_utc": au.t0_utc.strftime("%Y-%m-%d %H:%M:%S"),
                "kind": au.kind,
                "deltaP_over_P": au.delta_p_over_p,
                "gm_sha256": ev.gm_sha256,
                "omni_sha256": ev.omni_sha256,
            }
        )
    event_meta_df = pd.DataFrame(event_meta_rows)
    event_meta_df.to_csv(os.path.join(args.out_dir, "event_audit.csv"), index=False)

    # Helper to append predictions to unified list
    pred_records: List[Dict[str, object]] = []

    def record_predictions(
        model_name: str,
        seed: int,
        split: str,
        preds: np.ndarray,  # (M, 3)
        n_edges_arr: np.ndarray,
    ) -> None:
        wins = split_windows[split]
        y_true = split_data[split]["targets"].astype(np.float64)
        n_act = split_data[split]["n_active"]
        for i, w in enumerate(wins):
            au = ev_audit[w.event_id]
            phase = "pre_impact" if w.utc < au.t0_utc else "post_impact"
            for h_idx, h in enumerate(HORIZONS):
                yt = float(y_true[i, h_idx])
                yp = float(preds[i, h_idx])
                pred_records.append(
                    {
                        "model": model_name,
                        "seed": int(seed),
                        "split": split,
                        "event_id": int(w.event_id),
                        "event_name": w.event_name,
                        "year": int(w.year),
                        "utc": w.utc.strftime("%Y-%m-%d %H:%M:%S"),
                        "phase": phase,
                        "n_active_nodes": int(n_act[i]),
                        "n_edges_graph": int(n_edges_arr[i]),
                        "horizon": int(h),
                        "y_true": yt,
                        "y_pred": yp,
                        "signed_error": yp - yt,
                    }
                )

    training_log: List[Dict[str, object]] = []
    frozen_models: Dict[Tuple[str, int], nn.Module] = {}
    frozen_shuf_adj: Dict[Tuple[int, str], np.ndarray] = {}

    # 4. Baseline 1: Persistence (0 params)
    for split in ("train", "val", "test"):
        st = split_data[split]["symh_t"].astype(np.float64)
        p_per = np.repeat(st[:, None], 3, axis=1)
        record_predictions("persistence", 0, split, p_per, np.zeros(len(st), dtype=np.int32))
    training_log.append({"model": "persistence", "seed": 0, "n_params": 0, "notes": "y_hat(t+h) = SYM-H(t)"})

    # 5. Baseline 2: Global Ridge (alpha selected strictly on validation)
    W_ridge, b_ridge, best_alpha, ridge_val_mses = fit_global_ridge(
        split_data["train"]["global_seq"],
        split_data["train"]["symh_t"],
        split_data["train"]["targets"],
        split_data["val"]["global_seq"],
        split_data["val"]["symh_t"],
        split_data["val"]["targets"],
    )
    print(f"Global Ridge: best_alpha={best_alpha}, val_mses={ridge_val_mses}")
    training_log.append(
        {
            "model": "global_ridge",
            "seed": 0,
            "n_params": int(W_ridge.size + b_ridge.size),
            "best_alpha": best_alpha,
            "best_val_mse": ridge_val_mses[best_alpha],
            "val_mses": ridge_val_mses,
        }
    )

    # 6. Neural models: train + early-stop STRICTLY on train/val (DO NOT evaluate test yet!)
    neural_models = [
        "global_mlp",
        "gnn_identity",
        "gnn_magknn",
        "gnn_shuffled",
        "gnn_dynamic",
    ]
    adj_key_map = {
        "global_mlp": "A_identity",
        "gnn_identity": "A_identity",
        "gnn_magknn": "A_magknn",
        "gnn_dynamic": "A_dynamic",
    }

    for seed in args.seeds:
        # Build deterministic per-seed shuffled graphs for all splits
        for split in ("train", "val", "test"):
            frozen_shuf_adj[(seed, split)] = build_shuffled_adjacency_batch(
                split_data[split]["W_dynamic"],
                split_data[split]["n_active"].tolist(),
                split_data[split]["event_id"].tolist(),
                split_data[split]["k_idx"].tolist(),
                seed=seed,
                max_nodes=MAX_NODES,
            )

        for model_name in neural_models:
            if model_name == "gnn_shuffled":
                a_tr = frozen_shuf_adj[(seed, "train")]
                a_va = frozen_shuf_adj[(seed, "val")]
            else:
                akey = adj_key_map[model_name]
                a_tr = split_data["train"][akey]
                a_va = split_data["val"][akey]

            model, info = train_one_neural_model(
                model_name=model_name,
                seed=seed,
                train_data=split_data["train"],
                val_data=split_data["val"],
                adj_train=a_tr,
                adj_val=a_va,
                max_epochs=args.max_epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                dropout=args.dropout,
            )
            frozen_models[(model_name, seed)] = model
            training_log.append(info)
            print(
                f"Trained {model_name:14s} | seed={seed:4d} | params={info['n_params']:5d} | "
                f"best_ep={info['best_epoch']:3d}/{info['epochs_run']:3d} | "
                f"val_rmse={info['best_val_rmse_overall']:.3f} nT | {info['train_seconds']:.2f}s | RSS={get_rss_mb():.1f} MB"
            )

    # Assert strict parameter-count identity across all 4 GNN variants
    gnn_param_counts = {
        m: count_parameters(frozen_models[(m, args.seeds[0])])
        for m in ("gnn_identity", "gnn_magknn", "gnn_shuffled", "gnn_dynamic")
    }
    assert len(set(gnn_param_counts.values())) == 1, f"GNN param mismatch: {gnn_param_counts}"
    print(f"Verified identical GNN parameter counts across all 4 variants: {gnn_param_counts}")

    # 7. Freeze timestamp BEFORE touching held-out test set!
    freeze_utc = datetime.now(timezone.utc).isoformat()
    freeze_bj = datetime.now(BJ_TZ).isoformat()
    print(f"=== ALL MODELS FROZEN AT UTC={freeze_utc} / CST(BJ)={freeze_bj} ===")

    # 8. Post-freeze graph-effect diagnostic on trained gnn_dynamic weights (on validation set!)
    graph_effect_checks = []
    for seed in args.seeds:
        dyn_model = frozen_models[("gnn_dynamic", seed)]
        p_dyn = predict_neural(dyn_model, split_data["val"], split_data["val"]["A_dynamic"])
        p_id = predict_neural(dyn_model, split_data["val"], split_data["val"]["A_identity"])
        p_shf = predict_neural(dyn_model, split_data["val"], frozen_shuf_adj[(seed, "val")])
        p_knn = predict_neural(dyn_model, split_data["val"], split_data["val"]["A_magknn"])
        diff_id = float(np.max(np.abs(p_dyn - p_id)))
        rms_id = float(np.sqrt(np.mean((p_dyn - p_id) ** 2)))
        diff_shf = float(np.max(np.abs(p_dyn - p_shf)))
        rms_shf = float(np.sqrt(np.mean((p_dyn - p_shf) ** 2)))
        diff_knn = float(np.max(np.abs(p_dyn - p_knn)))
        assert diff_id > 1e-4 and diff_shf > 1e-4, "Graph perturbation had negligible effect!"
        graph_effect_checks.append(
            {
                "seed": seed,
                "max_abs_diff_dyn_vs_id": diff_id,
                "rms_diff_dyn_vs_id": rms_id,
                "max_abs_diff_dyn_vs_shuf": diff_shf,
                "rms_diff_dyn_vs_shuf": rms_shf,
                "max_abs_diff_dyn_vs_knn": diff_knn,
            }
        )
    print(f"Graph-effect check on frozen gnn_dynamic weights (val): {json.dumps(graph_effect_checks)}")

    # 9. Single-pass frozen evaluation across train, val, and held-out test
    for split in ("train", "val", "test"):
        p_ridge = predict_global_ridge(
            W_ridge, b_ridge, split_data[split]["global_seq"], split_data[split]["symh_t"]
        ).astype(np.float64)
        record_predictions(
            "global_ridge", 0, split, p_ridge, np.zeros(len(p_ridge), dtype=np.int32)
        )

    for seed in args.seeds:
        for model_name in neural_models:
            model = frozen_models[(model_name, seed)]
            for split in ("train", "val", "test"):
                if model_name == "gnn_shuffled":
                    adj = frozen_shuf_adj[(seed, split)]
                    n_edges = split_data[split]["n_edges_dynamic"]
                elif model_name == "gnn_dynamic":
                    adj = split_data[split]["A_dynamic"]
                    n_edges = split_data[split]["n_edges_dynamic"]
                elif model_name == "gnn_magknn":
                    adj = split_data[split]["A_magknn"]
                    n_edges = split_data[split]["n_edges_magknn"]
                else:
                    adj = split_data[split]["A_identity"]
                    n_edges = np.zeros(len(split_data[split]["n_active"]), dtype=np.int32)
                preds = predict_neural(model, split_data[split], adj)
                record_predictions(model_name, seed, split, preds, n_edges)

    pred_df = pd.DataFrame(pred_records)

    # Save full internal predictions (with y_true for local analysis) AND deliverable predictions (without raw y_true)
    pred_df.to_csv(os.path.join(args.out_dir, "predictions_internal.csv"), index=False)
    deliverable_cols = [
        "model",
        "seed",
        "split",
        "event_id",
        "event_name",
        "year",
        "utc",
        "phase",
        "n_active_nodes",
        "n_edges_graph",
        "horizon",
        "y_pred",
        "signed_error",
    ]
    pred_df[deliverable_cols].to_csv(
        os.path.join(args.out_dir, "predictions_all_seeds.csv"), index=False
    )

    # 10. Compute all metrics, per-event stats, event diffs, and bootstrap CIs
    (
        per_event_df,
        metrics_by_seed_df,
        metrics_summary_df,
        event_diff_df,
        bootstrap_df,
    ) = evaluate_predictions_table(pred_df, event_meta_df, args.seeds)

    per_event_df.to_csv(os.path.join(args.out_dir, "per_event_metrics.csv"), index=False)
    metrics_by_seed_df.to_csv(os.path.join(args.out_dir, "metrics_by_seed.csv"), index=False)
    metrics_summary_df.to_csv(os.path.join(args.out_dir, "metrics_summary.csv"), index=False)
    event_diff_df.to_csv(
        os.path.join(args.out_dir, "event_diff_dynamic_vs_identity.csv"), index=False
    )
    bootstrap_df.to_csv(os.path.join(args.out_dir, "bootstrap_intervals.csv"), index=False)

    # 11. Save run metadata JSON
    metadata = {
        "freeze_utc": freeze_utc,
        "freeze_bj": freeze_bj,
        "host": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "packages": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "threads": args.threads,
        "peak_or_final_rss_mb": round(get_rss_mb(), 2),
        "data_source": args.data_source,
        "expected_main_zip_sha256": EXPECTED_MAIN_ZIP_SHA256,
        "event_times_csv_sha256": sha256_file(args.event_times_csv),
        "seeds": args.seeds,
        "hyperparameters": {
            "lookback_diffs": 15,
            "horizons": list(HORIZONS),
            "max_nodes": MAX_NODES,
            "node_conv_dim": 16,
            "hidden_dim": 24,
            "num_mp_layers": 2,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "knn_k": 6,
            "dyn_min_common": 12,
            "dyn_r_thresh": 0.7,
        },
        "split_window_counts": {s: len(split_windows[s]) for s in ("train", "val", "test")},
        "station_count_stats": station_stats,
        "graph_density_stats": graph_stats,
        "scaler_train_only": scaler.to_dict(),
        "gnn_param_counts": gnn_param_counts,
        "graph_effect_checks_val": graph_effect_checks,
        "training_log": training_log,
        "supermag_acknowledgment_clean": clean_ack,
    }
    with open(os.path.join(args.out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Print concise summary to stdout
    print("\n=== HELD-OUT TEST SUMMARY (11 events, 335 windows, phase=all) ===")
    test_all = metrics_summary_df[
        (metrics_summary_df["split"] == "test") & (metrics_summary_df["phase"] == "all")
    ].sort_values(["horizon", "rmse_mean"])
    print(
        test_all[
            ["horizon", "model", "rmse_mean", "rmse_std", "mae_mean", "r_mean", "event_rmse_mean"]
        ].to_string(index=False)
    )

    print("\n=== PAIRED EVENT BOOTSTRAP: dynamic_minus_identity (TEST, 11 events) ===")
    b_sub = bootstrap_df[
        (bootstrap_df["split"] == "test")
        & (bootstrap_df["comparison"].isin(["dynamic_minus_identity", "dynamic_minus_shuffled", "magknn_minus_identity"]))
        & (bootstrap_df["phase"] == "all")
    ]
    print(
        b_sub[
            [
                "comparison",
                "horizon",
                "n_events",
                "n_improved",
                "equal_weight_mean_diff",
                "boot_ci_low_95",
                "boot_ci_high_95",
            ]
        ].to_string(index=False)
    )
    print(f"\nFinished cleanly. Outputs saved to: {args.out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate short-term SYM-H GNN models.")
    p.add_argument("--data-source", required=True, help="Path to main.zip or extracted data/ dir.")
    p.add_argument("--event-times-csv", required=True, help="Path to Table 1 event-times.csv (audit/stratification ONLY).")
    p.add_argument("--out-dir", required=True, help="Output directory for metrics/predictions/metadata.")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2026])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.15)
    return p.parse_args()


if __name__ == "__main__":
    run_all(parse_args())
