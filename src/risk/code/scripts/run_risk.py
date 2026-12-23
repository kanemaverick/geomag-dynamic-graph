#!/usr/bin/env python3
"""CLI entrypoint for frozen out-of-sample exploratory risk verification."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from geomag_risk.pipeline import mirror_to_evidence, run_risk_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run frozen out-of-sample exploratory risk verification for 3h Dst<=-50 nT crossing."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("../data/hourly_qc.npz"),
        help="Path to official QC dataset hourly_qc.npz",
    )
    parser.add_argument(
        "--physics-features",
        type=Path,
        default=Path("../../evidence/physics/forecast_features.csv.gz"),
        help="Path to strictly causal forecast_features.csv.gz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Local output directory inside study/risk/",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=None,
        help="Optional evidence directory (e.g. ../../evidence/risk) to mirror clean deliverables + source archive",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=2000,
        help="Number of paired calendar-block bootstrap replicates (default: 2000, must be >= 1000)",
    )
    args = parser.parse_args()

    if args.n_boot < 1000:
        raise ValueError(f"--n-boot must be >= 1000, got {args.n_boot}")

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )

    run_risk_pipeline(
        npz_path=args.data,
        forecast_features_path=args.physics_features,
        out_dir=args.out,
        n_boot=args.n_boot,
    )

    if args.evidence is not None:
        code_root = Path(__file__).resolve().parent.parent
        mirror_to_evidence(
            results_dir=args.out,
            code_src_root=code_root,
            evidence_dir=args.evidence,
        )


if __name__ == "__main__":
    main()
