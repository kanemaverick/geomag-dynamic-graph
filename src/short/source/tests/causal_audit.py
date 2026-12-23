"""Exhaustive numpy-only causal / mask / stratification audit on the real archive (no torch needed).

Added after the frozen training run (audit only; no model, parameter or data change).

Checks (all 1104 windows, every event, every split):
  A. Future-perturbation invariance: for every window issue time t_k, everything strictly after t_k
     (station values, station set incl. synthetic new stations, all OMNI including target levels) is replaced;
     raw window, active-station list, standardised tensors and all graphs must be bit-identical.
  B. Independent recomputation of the dN/dE/dZ 1-min differences and masks directly from the parsed
     station records (separate naive code), compared with the pipeline's node_diffs_raw / node_diff_mask,
     plus: masked entries are exactly zero in the encoded tensors; global obs masks == isfinite(raw).
  C. Window inclusion depends only on target / timestamp availability: dropping ALL future station
     records (timestamps kept) never removes a window.
  D. phase / t0 / Table-1 information is not referenced in the feature or model code (static scan).
  E. Test-set completeness: 11 test events, 2015-2017 only, event windows never cross splits.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import data_io, dataset  # noqa: E402
from src.data_io import load_all_events  # noqa: E402
from src.dataset import (  # noqa: E402
    HORIZONS,
    LOOKBACK_DIFFS,
    OMNI_SELECTED_IDX,
    encode_window_tensors,
    extract_causal_window,
    fit_causal_scaler,
    build_raw_windows,
)

ENC_KEYS = ("node_seq", "node_coord", "node_mask", "global_seq", "A_identity", "A_magknn", "A_dynamic", "W_dynamic")


def perturb_future(ev, k, rng):
    """Change future targets as well, keeping them finite to leave labels available."""
    omni = ev.omni_array.copy()
    omni[k + 1 :] = rng.normal(0.0, 1e4, size=omni[k + 1 :].shape)
    gm = list(ev.gm_records[: k + 1])
    for fut in range(k + 1, len(ev.timestamps)):
        rec = ev.gm_records[fut]
        kept = {}
        for i, (sid, vals) in enumerate(sorted(rec.items())):
            if i % 2 == 0:
                kept[sid] = vals + rng.normal(0.0, 1e4, size=7)
        kept["ZZ1"] = np.array([1234.0, -5678.0, 910.0, 12.0, 70.0, 0.0, 90.0])
        kept["ZZ2"] = np.array([-4321.0, 8765.0, -109.0, 6.0, 65.0, 0.0, 80.0])
        gm.append(kept)
    return dataclasses.replace(ev, gm_records=gm, omni_array=omni)


def naive_diffs(ev, k, stid):
    """Independent per-station dN,dE,dZ for steps [k-14..k]: value(t)-value(t-1), NaN if either side missing."""
    out = np.full((LOOKBACK_DIFFS, 3), np.nan)
    m = np.zeros(LOOKBACK_DIFFS)
    for s in range(LOOKBACK_DIFFS):
        t1 = k - LOOKBACK_DIFFS + s + 1
        t0 = t1 - 1
        a = ev.gm_records[t0].get(stid)
        b = ev.gm_records[t1].get(stid)
        if a is None or b is None:
            continue
        x0, x1 = a[:3], b[:3]
        if np.isfinite(x0).all() and np.isfinite(x1).all():
            out[s] = x1 - x0
            m[s] = 1.0
    return out, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()

    events, _ = load_all_events(args.data_dir)
    windows = build_raw_windows(events)
    scaler = fit_causal_scaler([w for w in windows if w.split == "train"])
    ev_by_id = {e.event_id: e for e in events}
    rng = np.random.default_rng(777)

    # ---- A + B + C ----
    nA = nB = nC = 0
    max_enc_diff = 0.0
    for w in windows:
        ev = ev_by_id[w.event_id]
        k = w.k_idx
        enc = encode_window_tensors(w, scaler)

        # A. future perturbation
        evp = perturb_future(ev, k, rng)
        wp = extract_causal_window(evp, k)
        assert wp is not None, f"window lost after future perturbation ev={w.event_id} k={k}"
        assert wp.active_stations == w.active_stations
        for attr in ("node_diffs_raw", "node_diff_mask", "node_mlt", "node_mlat", "global_raw_16"):
            a, b = getattr(w, attr), getattr(wp, attr)
            assert np.array_equal(a, b, equal_nan=True), f"{attr} changed by future perturbation"
        assert w.symh_t == wp.symh_t
        assert not np.array_equal(w.targets, wp.targets)
        encp = encode_window_tensors(wp, scaler)
        for key in ENC_KEYS:
            d = float(np.max(np.abs(enc[key] - encp[key]))) if enc[key].size else 0.0
            max_enc_diff = max(max_enc_diff, d)
            assert d == 0.0, f"{key} changed by future perturbation: {d}"
        nA += 1

        # B. independent recomputation of differences & masks
        for i, stid in enumerate(w.active_stations):
            d, m = naive_diffs(ev, k, stid)
            assert np.array_equal(m, w.node_diff_mask[i]), f"mask mismatch {stid}"
            assert np.array_equal(d, w.node_diffs_raw[i], equal_nan=True), f"diff mismatch {stid}"
            # encoded: masked entries exactly zero
            bad = m < 0.5
            assert np.all(enc["node_seq"][i, bad, :] == 0.0)
            assert np.array_equal(enc["node_seq"][i, :, 3], m.astype(np.float32))
        n_act = len(w.active_stations)
        assert np.all(enc["node_seq"][n_act:] == 0.0) and np.all(enc["node_mask"][n_act:] == 0.0)
        assert np.all(enc["node_mask"][:n_act] == 1.0)
        raw16 = ev.omni_array[k - LOOKBACK_DIFFS : k + 1][:, OMNI_SELECTED_IDX]
        assert np.array_equal(raw16, w.global_raw_16, equal_nan=True)
        assert np.array_equal(enc["global_seq"][:, 10:], np.isfinite(raw16[1:]).astype(np.float32))
        # stations active must be present at t_k with finite MLT/MLAT
        for stid in w.active_stations:
            rec = ev.gm_records[k][stid]
            assert np.isfinite(rec[3]) and np.isfinite(rec[4])
        # targets are exactly OMNI SYM-H at t+5/10/15 (timestamps verified 60 s apart)
        for hi, h in enumerate(HORIZONS):
            assert (ev.timestamps[k + h] - ev.timestamps[k]).total_seconds() == 60 * h
            assert w.targets[hi] == ev.omni_array[k + h, 0]
        nB += 1

        # C. window inclusion independent of future station records (timestamps kept, records emptied)
        ev_empty = dataclasses.replace(ev, gm_records=list(ev.gm_records[: k + 1]) + [{} for _ in ev.gm_records[k + 1 :]])
        assert extract_causal_window(ev_empty, k) is not None, "inclusion depends on future station data"
        nC += 1

    print(f"[A] future-perturbation invariance: {nA} windows, max |encoded diff| = {max_enc_diff}")
    print(f"[B] independent diff/mask recomputation + zero-masked encodings: {nB} windows OK")
    print(f"[C] window inclusion independent of future station records: {nC} windows OK")

    # ---- D. static scan (AST identifiers only; docstrings/comments ignored) ----
    forbidden_ids = {"t0", "t0_utc", "phase", "EventTimeAudit", "delta_p_over_p", "kind", "load_event_times_audit", "event_times_csv"}
    for name in ("dataset.py", "models.py"):
        tree = ast.parse(open(os.path.join(ROOT, "src", name), encoding="utf-8").read())
        ids = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                ids.add(node.id)
            elif isinstance(node, ast.Attribute):
                ids.add(node.attr)
            elif isinstance(node, ast.arg):
                ids.add(node.arg)
            elif isinstance(node, ast.keyword) and node.arg:
                # np.argsort(kind="mergesort") is a literal sorting method, not an event type.
                if node.arg == "kind" and isinstance(node.value, ast.Constant) and node.value.value == "mergesort":
                    continue
                ids.add(node.arg)
        assert not (ids & forbidden_ids), f"{name} uses stratification/Table-1 identifiers: {ids & forbidden_ids}"
    fn_src = inspect.getsource(data_io.load_all_events)
    fn_ids = {n.id for n in ast.walk(ast.parse(fn_src)) if isinstance(n, ast.Name)}
    assert not (fn_ids & forbidden_ids), "load_all_events touches Table-1 identifiers"
    print("[D] feature/model code uses no t0/phase/Table-1 identifiers (AST scan) OK")

    # ---- E. split completeness ----
    by_split = {"train": set(), "val": set(), "test": set()}
    for w in windows:
        by_split[w.split].add(w.event_id)
    assert {s: len(v) for s, v in by_split.items()} == {"train": 18, "val": 8, "test": 11}
    assert by_split["test"] == set(range(27, 38))
    assert by_split["train"] == set(range(1, 19)) and by_split["val"] == set(range(19, 27))
    test_wins = [w for w in windows if w.split == "test"]
    assert len(test_wins) == 335 and min(w.year for w in test_wins) >= 2015 and max(w.year for w in test_wins) <= 2017
    print("[E] splits 18/8/11 by event; test = events 27-37, 335 windows, 2015-2017 OK")
    print("\nCAUSAL AUDIT PASSED.")


if __name__ == "__main__":
    main()
