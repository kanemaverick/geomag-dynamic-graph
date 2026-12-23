#!/usr/bin/env python3
"""AutoResearch Verify script: trains gnn_dynamic_obs on Train, evaluates 3-horizon mean RMSE on Val.

Prints a single float on the final line (Validation 3-horizon arithmetic mean RMSE, lower is better)
and writes structured validation diagnostics to outputs/last_verify.json.
Never touches the 2023-2024 Test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

import numpy as np

from src.config import ExperimentConfig
from src.dataset import load_hourly_npz, prepare_dataset
from src.evaluate import compute_metrics
from src.train import (
    configure_resources,
    evaluate_swap_graph_sensitivity,
    get_device,
    train_single_model,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoResearch Verify: Val 3-horizon mean RMSE for gnn_dynamic_obs")
    parser.add_argument("--data", type=str, default="../../data/hourly.npz", help="Relative path to hourly.npz")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out-json", type=str, default="outputs/last_verify.json")
    args = parser.parse_args()

    cfg = ExperimentConfig()
    if args.seed is not None:
        cfg.val_seed = args.seed
    if args.epochs is not None:
        cfg.epochs = args.epochs

    configure_resources(cfg.num_threads)
    device = get_device(args.device)

    data_path = (EXP_ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}", file=sys.stderr)
        return 2

    raw, meta = load_hourly_npz(data_path)
    data = prepare_dataset(raw, meta, cfg)

    res = train_single_model(
        model_name="gnn_dynamic_obs",
        data=data,
        cfg=cfg,
        seed=cfg.val_seed,
        device=device,
        eval_test=False,  # STRICT: never touch Test set during Verify / AutoResearch!
        keep_state_dict=True,
    )

    val_idx = data.split_indices["val"]
    val_y = data.dst[val_idx[:, None] + np.array([1, 2, 3])[None, :]]
    pers_val = np.repeat(data.dst[val_idx][:, None], 3, axis=1)
    metrics = compute_metrics(res.val_pred, val_y, pers_val)

    # Also verify graph-swap sensitivity on Val with the trained weights
    swap_diag = evaluate_swap_graph_sensitivity(
        state_dict=res.state_dict,
        data=data,
        split="val",
        cfg=cfg,
        seed=cfg.val_seed,
        device=device,
    )

    out_path = EXP_ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": cfg.to_dict(),
        "meta": meta,
        "device": str(device),
        "n_train": int(len(data.split_indices["train"])),
        "n_val": int(len(data.split_indices["val"])),
        "num_params": int(res.num_params),
        "best_epoch": int(res.best_epoch),
        "train_seconds": float(res.train_seconds),
        "val_metrics": metrics,
        "val_swap_graph_sensitivity": swap_diag,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save val predictions for Guard verification
    np.savez_compressed(
        EXP_ROOT / "outputs/last_verify_preds.npz",
        val_idx=val_idx,
        val_pred=res.val_pred,
        val_y=val_y,
    )

    # Final line MUST be the scalar metric (lower is better)
    print(f"{metrics['rmse_mean3']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
