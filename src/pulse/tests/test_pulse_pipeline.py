"""Unit and output contract tests for study/pulse SuperMAG pressure-pulse analysis."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

PULSE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PULSE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_pulse import (  # noqa: E402
    density_from_corr,
    exact_two_sided_sign_p,
    pairwise_corr_matrix,
    pairwise_vector_nez_corr,
)


def test_pairwise_corr_exact_with_missing():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(20, 4))
    X[:, 1] = 2.5 * X[:, 0] - 1.0  # exact r = +1.0
    X[:, 2] = -0.8 * X[:, 0] + 0.5 # exact r = -1.0
    X[0, 1] = np.nan
    X[5, 1] = np.nan  # 18 jointly valid -> >=17

    R, vp = pairwise_corr_matrix(X, min_joint=17)
    assert vp[0, 1] and math.isclose(R[0, 1], 1.0, abs_tol=1e-12)
    assert vp[0, 2] and math.isclose(R[0, 2], -1.0, abs_tol=1e-12)
    assert vp[1, 2] and math.isclose(R[1, 2], -1.0, abs_tol=1e-12)

    # Drop 4 points -> 16 jointly valid < 17 -> invalid pair
    X[1:3, 1] = np.nan
    R2, vp2 = pairwise_corr_matrix(X, min_joint=17)
    assert not vp2[0, 1]

    dens, ne, nvp = density_from_corr(R, vp, thr=0.7)
    assert nvp == 6  # C(4, 2)
    assert ne >= 1


def test_vector_nez_corr_properties():
    rng = np.random.default_rng(7)
    U = np.zeros((20, 3, 3), dtype=np.float64)
    U[:, 0, :] = rng.normal(size=(20, 3))
    U[:, 1, :] = 3.0 * U[:, 0, :] + np.array([10.0, -5.0, 2.0])  # affine identical -> r=1
    U[:, 2, :] = -U[:, 0, :]  # exact anti-correlated -> r=-1
    U[2, 1, 0] = np.nan  # 19 jointly valid 3D vectors -> >=17

    R, vp = pairwise_vector_nez_corr(U, min_joint=17)
    assert vp[0, 1] and math.isclose(R[0, 1], 1.0, abs_tol=1e-12)
    assert vp[0, 2] and math.isclose(R[0, 2], -1.0, abs_tol=1e-12)


def test_exact_sign_test():
    assert math.isclose(exact_two_sided_sign_p(5, 10), 1.0, abs_tol=1e-12)
    assert math.isclose(exact_two_sided_sign_p(10, 10), 2.0 / 1024.0, abs_tol=1e-12)


@pytest.mark.skipif(not (PULSE_DIR / "pulse_data_audit.json").exists(), reason="Analysis not run yet")
def test_pulse_outputs_contract():
    audit = json.loads((PULSE_DIR / "pulse_data_audit.json").read_text(encoding="utf-8"))
    assert audit["ground_magnetometer_audit"]["total_minute_headers"] == 3108
    assert audit["ground_magnetometer_audit"]["total_declared_rows"] == 208030
    assert audit["ground_magnetometer_audit"]["total_actual_rows"] == 208030
    assert audit["ground_magnetometer_audit"]["stnum_mismatches"] == 0
    assert audit["ground_magnetometer_audit"]["duplicate_rows"] == 0
    assert audit["acknowledgement_verification"]["all_37_files_identical"] is True
    assert audit["protocol"]["n_valid_events"] == 36

    ack_txt = (PULSE_DIR / "supermag_acknowledgements.txt").read_text(encoding="utf-8")
    assert "SuperMAG" in ack_txt
    assert "@" not in ack_txt and "240-228" not in ack_txt

    with (PULSE_DIR / "pulse_per_event_results.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 37
    valid_rows = [r for r in rows if r["status"] == "VALID"]
    assert len(valid_rows) == 36
    ev15 = next(r for r in rows if int(r["event_id"]) == 15)
    assert ev15["status"] != "VALID"
