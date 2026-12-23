#!/usr/bin/env python3
"""Additive post-hoc CLI: 68-station LOSO influence, pre-3h high-lat concentration, S1-S4 polarity & LRV audit.

Strictly additive: reads frozen primary results without modifying them, writes ONLY to
`results/station_influence/` and `../../evidence/physics/station_influence/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time as pytime
from datetime import datetime, timezone
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "2")

import numpy as np
import pandas as pd

from geomag_physics.io_data import (
    apply_common_mode_removal,
    compute_horizontal_H,
    compute_hourly_diff,
    load_hourly_npz,
)
from geomag_physics.station_influence import (
    build_hour_graph_cache,
    compute_loso_station_influence,
    compute_lrv_quality_and_neighbors,
    compute_pre3_highlat_concentration,
    compute_s1_s4_lrv_l1o_and_polarity,
)

LOGGER = logging.getLogger("geomag_physics.station_influence")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Post-hoc station-influence, high-lat concentration, S1-S4 polarity, and LRV audit."
    )
    p.add_argument("--data", type=Path, default=Path("../data/hourly_qc.npz"))
    p.add_argument("--primary-results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/station_influence"))
    p.add_argument("--evidence", type=Path, default=Path("../../evidence/physics/station_influence"))
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--no-evidence-copy", action="store_true")
    return p.parse_args()


def _get_git_commit(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    except Exception:
        return "uncommitted"


def main() -> None:
    args = parse_args()
    t0 = pytime.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)

    log_path = args.out / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )

    LOGGER.info("Loading official dataset %s (allow_pickle=False)", args.data)
    ds = load_hourly_npz(args.data)
    H = compute_horizontal_H(ds.B)
    dH_raw = compute_hourly_diff(H)

    # Apply same documented baseline-step 1h-diff masks (none fall in 2023-2024; kept identical to primary)
    qc_rep_path = args.data.parent / "hourly_qc_report.json"
    if qc_rep_path.exists():
        qc_rep = json.loads(qc_rep_path.read_text(encoding="utf-8"))
        code_to_idx = {str(c): i for i, c in enumerate(ds.codes)}
        for entry in qc_rep.get("baseline_step_transitions_preserved", []):
            code = str(entry.get("code", ""))
            step_utc = str(entry.get("step_utc", ""))
            if code in code_to_idx and step_utc:
                tm = np.flatnonzero(ds.time == np.datetime64(step_utc, "h"))
                if tm.size == 1:
                    dH_raw[int(tm[0]), code_to_idx[code]] = np.nan

    dH_cmr_mean = apply_common_mode_removal(dH_raw, mode="mean")

    # Read frozen primary 49 events, 49 quiet controls, 49 at-risk controls, and S1-S4 snapshot summary
    events_all = pd.read_csv(args.primary_results / "events_dst50.csv")
    events_49 = events_all[events_all["is_nonoverlap_48h"] == True].copy()  # noqa: E712
    quiet_49 = pd.read_csv(args.primary_results / "controls_dst50_nonoverlap.csv")
    at_risk_49 = pd.read_csv(args.primary_results / "controls_at_risk_dst50_nonoverlap.csv")
    snap_sum = pd.read_csv(args.primary_results / "snapshot_summary.csv")

    LOGGER.info(
        "Loaded frozen primary catalogs: %d non-overlapping Dst<=-50 events, %d quiet, %d at-risk, %d snapshots",
        len(events_49),
        len(quiet_49),
        len(at_risk_49),
        len(snap_sum),
    )

    # Collect exact evaluation hours (lags -24..-15 and -3..-1) for all 49 storm/quiet/at-risk centers
    eval_lags = list(range(-24, -14)) + [-3, -2, -1]
    centers = np.concatenate(
        [
            events_49["t_idx"].to_numpy(dtype=np.int64),
            quiet_49["control_t_idx"].to_numpy(dtype=np.int64),
            at_risk_49["control_t_idx"].to_numpy(dtype=np.int64),
        ]
    )
    t_needed = sorted({int(c) + lg for c in centers for lg in eval_lags if 0 <= int(c) + lg < ds.n_times})
    LOGGER.info("Building exact r>=0.7 adjacency/valid-pair cache for %d unique evaluation hours...", len(t_needed))
    cache = build_hour_graph_cache(dH_raw, ds.mlat, t_needed, threshold=0.7)

    # 1. 68-station exact LOSO influence
    LOGGER.info("Running exact 68-station LOSO influence analysis...")
    loso_station_df, loso_summary_df = compute_loso_station_influence(
        cache,
        ds.codes,
        ds.lat,
        ds.lon,
        ds.mlat,
        ds.mlon,
        events_49,
        quiet_49,
        at_risk_49,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
    )
    loso_station_df.to_csv(args.out / "loso_station_influence.csv", index=False)
    loso_summary_df.to_csv(args.out / "loso_summary.csv", index=False)

    # 2. Pre-3h high-latitude endpoint concentration (storm vs quiet control)
    LOGGER.info("Computing per-event pre-3h high-latitude single-station concentration...")
    conc_events_df, conc_summary_df = compute_pre3_highlat_concentration(
        cache, ds.codes, ds.mlat, events_49, quiet_49
    )
    conc_events_df.to_csv(args.out / "pre3_highlat_concentration_events.csv", index=False)
    conc_summary_df.to_csv(args.out / "pre3_highlat_concentration_summary.csv", index=False)

    # 3. S1-S4 original, drop-LRV, L1O, L1O+drop-LRV, CMR, opposite polarity (r<=-0.7, |r|>=0.7) & S2 dH sign summary
    LOGGER.info("Computing S1-S4 drop-LRV, L1O, opposite-polarity, and S2 final-hour dH sign diagnostics...")
    s14_df, s2_sign_df = compute_s1_s4_lrv_l1o_and_polarity(
        ds.time, dH_raw, dH_cmr_mean, ds.codes, ds.mlat, snap_sum, threshold=0.7
    )
    s14_df.to_csv(args.out / "s1_s4_lrv_l1o_polarity.csv", index=False)
    s2_sign_df.to_csv(args.out / "s2_final_hour_dh_sign_summary.csv", index=False)

    # 4. Neutral LRV data-quality & neighbor-consistency audit
    LOGGER.info("Computing LRV data-quality and neighbor-consistency audit...")
    storm_pre_ts = [int(c) + lg for c in events_49["t_idx"].to_numpy(dtype=np.int64) for lg in (-3, -2, -1)]
    lrv_audit_df = compute_lrv_quality_and_neighbors(
        ds.time, ds.B, dH_raw, ds.codes, ds.lat, ds.lon, ds.mlat, ds.mlon, storm_pre_ts
    )
    lrv_audit_df.to_csv(args.out / "lrv_quality_and_neighbors.csv", index=False)

    # 5. Manifest
    module_root = Path(__file__).resolve().parents[1]
    manifest = {
        "module": "study/physics/station_influence",
        "diagnostic_type": "case_driven_post_hoc_sensitivity",
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(pytime.monotonic() - t0, 2),
        "git_commit": _get_git_commit(module_root),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
        "dataset": ds.metadata,
        "primary_catalogs_used": {
            "n_events_dst50_nonoverlap": int(len(events_49)),
            "n_quiet_controls": int(len(quiet_49)),
            "n_at_risk_controls": int(len(at_risk_49)),
            "n_unique_eval_hours": int(len(t_needed)),
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 6. Mirror ONLY into evidence/physics/station_influence (never touch parent evidence files!)
    if not args.no_evidence_copy and args.evidence is not None:
        args.evidence.mkdir(parents=True, exist_ok=True)
        for fname in (
            "loso_station_influence.csv",
            "loso_summary.csv",
            "pre3_highlat_concentration_events.csv",
            "pre3_highlat_concentration_summary.csv",
            "s1_s4_lrv_l1o_polarity.csv",
            "s2_final_hour_dh_sign_summary.csv",
            "lrv_quality_and_neighbors.csv",
            "manifest.json",
            "run.log",
        ):
            src = args.out / fname
            if src.exists():
                shutil.copy2(src, args.evidence / fname)

        for doc_name in ("STATION_INFLUENCE_METHODS.md",):
            dsrc = module_root / doc_name
            if dsrc.exists():
                shutil.copy2(dsrc, args.evidence / doc_name)

        # Clean reproducible code copy for this additive sub-analysis (no raw data, no venv)
        code_dir = args.evidence / "code"
        code_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(module_root / "src/geomag_physics/station_influence.py", code_dir / "station_influence.py")
        shutil.copy2(module_root / "scripts/run_station_influence.py", code_dir / "run_station_influence.py")
        shutil.copy2(module_root / "tests/test_station_influence.py", code_dir / "test_station_influence.py")
        LOGGER.info("Mirrored station-influence deliverables to %s", args.evidence)

    LOGGER.info("Station-influence post-hoc diagnostic completed in %.2f s", pytime.monotonic() - t0)


if __name__ == "__main__":
    main()
