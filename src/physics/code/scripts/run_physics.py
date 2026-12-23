#!/usr/bin/env python3
"""Relative-path CLI entrypoint for geomagnetic network physical verification."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Support direct execution without global installation (e.g., Anaconda)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# Enforce resource cap (max 2 CPU threads) before heavy BLAS imports
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "2")

from geomag_physics.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Geomagnetic observatory correlation network physical verification and figures."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("../data/hourly_qc.npz"),
        help="Path to official shared hourly_qc.npz dataset (default: ../data/hourly_qc.npz)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output directory inside study/physics (default: results)",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path("../../evidence/physics"),
        help="Evidence mirror directory (default: ../../evidence/physics)",
    )
    parser.add_argument(
        "--topology-start",
        type=str,
        default="2020-01-01T00",
        help="Start UTC hour for retained hourly topology table (default: 2020-01-01T00)",
    )
    parser.add_argument(
        "--test-start",
        type=str,
        default="2023-01-01T00",
        help="Independent test period start UTC hour (default: 2023-01-01T00)",
    )
    parser.add_argument(
        "--test-end",
        type=str,
        default="2024-12-31T23",
        help="Independent test period end UTC hour (default: 2024-12-31T23)",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=10000,
        help="Number of event-level bootstrap resamples (default: 10000)",
    )
    parser.add_argument(
        "--n-perm",
        type=int,
        default=10000,
        help="Number of Monte Carlo sign-flip permutations when N > 14 (default: 10000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261223,
        help="Deterministic PRNG seed (default: 20261223)",
    )
    parser.add_argument(
        "--no-evidence-copy",
        action="store_true",
        help="Skip mirroring deliverables to --evidence",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        data_path=args.data,
        out_dir=args.out,
        evidence_dir=None if args.no_evidence_copy else args.evidence,
        topology_start=args.topology_start,
        test_start=args.test_start,
        test_end=args.test_end,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
