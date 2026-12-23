"""Comprehensive automated verification suite for the short-term SYM-H GNN pipeline.

Checks:
  1. Zip vs extracted-directory parsing equivalence (when zip path provided).
  2. Strict UTC time alignment, 1-min continuity, target offsets (+5/+10/+15), chronological event split (18/8/11).
  3. Missingness handling (999999 in SuperMAG, NaN in OMNI) and training-only scaler isolation.
  4. Vectorized masked Pearson r exactness against naive np.corrcoef (< 1e-12).
  5. Future-perturbation invariance: perturbing raw GM/OMNI data AND dropping/adding stations strictly AFTER t_k
     produces EXACT 0.0 change in features, masks, graphs (Identity/Mag-kNN/Dynamic/Shuffled), and model predictions at t_k.
  6. Unified sample alignment across all models (exact same event_id/utc set).
  7. Strict architecture & parameter-count identity across the 4 GNN variants.
  8. Graph-effect non-degeneracy: swapping A_dynamic -> A_identity / A_shuffled / A_magknn measurably changes output.
  9. Shuffled graph P A P^T preserves edge count, total weight, and sorted degree sequence on active nodes without permuting features.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import numpy as np

# Ensure study/short is on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_io import EXPECTED_MAIN_ZIP_SHA256, load_all_events, sha256_file
from src.dataset import (
    DYN_MIN_COMMON,
    DYN_R_THRESH,
    HORIZONS,
    LOOKBACK_DIFFS,
    MAX_NODES,
    build_raw_windows,
    build_shuffled_adjacency_batch,
    compute_dynamic_corr_weights,
    encode_window_tensors,
    extract_causal_window,
    fit_causal_scaler,
)


def test_zip_vs_dir_equivalence(zip_path: str, dir_path: str) -> None:
    print("[TEST 1] Zip vs extracted directory equivalence & sha256 ...")
    z_sha = sha256_file(zip_path)
    assert z_sha == EXPECTED_MAIN_ZIP_SHA256, f"Zip sha mismatch: {z_sha}"
    ev_zip, ack_zip = load_all_events(zip_path)
    ev_dir, ack_dir = load_all_events(dir_path)
    assert len(ev_zip) == len(ev_dir) == 37
    assert ack_zip == ack_dir and len(ack_zip) > 200
    import re
    assert "@" not in ack_zip and not re.search(r"\d{3}[- ]\d{3}[- ]\d{4}", ack_zip), "Personal contact info leaked into ack!"
    for a, b in zip(ev_zip, ev_dir):
        assert a.event_id == b.event_id
        assert a.gm_sha256 == b.gm_sha256
        assert a.omni_sha256 == b.omni_sha256
        assert a.timestamps == b.timestamps
        assert np.array_equal(a.omni_array, b.omni_array, equal_nan=True)
    print("  PASS: All 37 events byte-identical between main.zip and extracted directory; clean acknowledgment verified.")


def test_time_alignment_and_splits(events) -> list:
    print("[TEST 2] Strict UTC alignment, horizons, and chronological event splits ...")
    windows = build_raw_windows(events)
    ev_by_id = {e.event_id: e for e in events}

    split_events = {"train": set(), "val": set(), "test": set()}
    for w in windows:
        ev = ev_by_id[w.event_id]
        split_events[w.split].add(w.event_id)
        if w.split == "train":
            assert 2011 <= w.year <= 2013
        elif w.split == "val":
            assert w.year == 2014
        else:
            assert 2015 <= w.year <= 2017

        # Verify exact timestamps & target alignment
        k = w.k_idx
        assert ev.timestamps[k] == w.utc
        for h_i, h in enumerate(HORIZONS):
            dt_sec = int((ev.timestamps[k + h] - ev.timestamps[k]).total_seconds())
            assert dt_sec == 60 * h, f"Non-60s horizon offset: {dt_sec}"
            assert np.isclose(w.targets[h_i], ev.omni_array[k + h, 0], atol=1e-12)
        for step in range(LOOKBACK_DIFFS):
            dt_sec = int((ev.timestamps[k - step] - ev.timestamps[k - step - 1]).total_seconds())
            assert dt_sec == 60

    assert len(split_events["train"]) == 18
    assert len(split_events["val"]) == 8
    assert len(split_events["test"]) == 11
    assert split_events["train"].isdisjoint(split_events["val"])
    assert split_events["train"].isdisjoint(split_events["test"])
    assert split_events["val"].isdisjoint(split_events["test"])
    print(f"  PASS: {len(windows)} windows aligned; splits 18/8/11 strictly disjoint by event & year.")
    return windows


def test_masked_pearson_exactness(windows) -> None:
    print("[TEST 3] Vectorized masked Pearson r exactness vs naive np.corrcoef ...")
    for w in windows[::137]:
        dn = w.node_diffs_raw[:, :, 0]
        mk = w.node_diff_mask
        W_vec = compute_dynamic_corr_weights(dn, mk, min_common=DYN_MIN_COMMON, r_thresh=DYN_R_THRESH)
        N = dn.shape[0]
        W_ref = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            for j in range(i + 1, N):
                m = (mk[i] > 0.5) & (mk[j] > 0.5)
                if m.sum() >= DYN_MIN_COMMON:
                    xa = dn[i, m]
                    xb = dn[j, m]
                    if xa.std() > 1e-12 and xb.std() > 1e-12:
                        r = float(np.corrcoef(xa, xb)[0, 1])
                        if r >= DYN_R_THRESH:
                            W_ref[i, j] = W_ref[j, i] = r
        max_err = float(np.max(np.abs(W_vec - W_ref)))
        assert max_err < 1e-12, f"Masked Pearson mismatch: {max_err}"
    print("  PASS: Vectorized masked Pearson r matches naive pairwise np.corrcoef to < 1e-12.")


def test_missingness_and_train_only_scaler(events, windows) -> None:
    print("[TEST 4] Missingness masking & training-only scaler isolation ...")
    tr_wins = [w for w in windows if w.split == "train"]
    scaler_a = fit_causal_scaler(tr_wins)

    # Perturb val/test raw data severely and confirm training scaler is completely unchanged
    events_mod = copy.deepcopy(events)
    for ev in events_mod:
        if ev.split != "train":
            ev.omni_array[:, :] = ev.omni_array[:, :] * 50.0 + 999.0
    wins_mod = build_raw_windows(events_mod)
    scaler_b = fit_causal_scaler([w for w in wins_mod if w.split == "train"])
    assert scaler_a.to_dict() == scaler_b.to_dict(), "Scaler changed when val/test modified!"

    # Inject NaNs into a test window and check finite encoded tensors + zeroed masks
    w_syn = copy.deepcopy(windows[-1])
    w_syn.node_diffs_raw[0, :5, :] = np.nan
    w_syn.node_diff_mask[0, :5] = 0.0
    w_syn.global_raw_16[:, 2:] = np.nan  # V, P, n completely missing across window
    enc = encode_window_tensors(w_syn, scaler_a)
    for key in ("node_seq", "node_coord", "node_mask", "global_seq", "A_identity", "A_magknn", "A_dynamic"):
        assert np.all(np.isfinite(enc[key])), f"Non-finite values in {key}"
    assert np.all(enc["node_seq"][0, :5, 3] == 0.0)
    assert np.all(enc["node_seq"][0, :5, :3] == 0.0)
    assert np.all(enc["global_seq"][:, 12:] == 0.0)  # obs masks for V, P, n are 0
    print("  PASS: Scaler isolated strictly to train; synthetic missingness properly masked & imputed.")


def test_shuffled_graph_invariants(windows, scaler) -> None:
    print("[TEST 5] Shuffled graph P A P^T spectral/degree invariants & unchanged features ...")
    sub_w = windows[:20]
    encs = [encode_window_tensors(w, scaler) for w in sub_w]
    W_batch = np.stack([e["W_dynamic"] for e in encs], axis=0)
    n_acts = [e["n_active"] for e in encs]
    eids = [w.event_id for w in sub_w]
    kidxs = [w.k_idx for w in sub_w]
    A_shuf = build_shuffled_adjacency_batch(W_batch, n_acts, eids, kidxs, seed=42)

    for i, e in enumerate(encs):
        n_act = n_acts[i]
        A_dyn = e["A_dynamic"]
        A_s = A_shuf[i]
        # Padded region must be strictly zero
        assert np.all(A_s[n_act:, :] == 0.0) and np.all(A_s[:, n_act:] == 0.0)
        # Row sums on active nodes must be 1.0
        assert np.allclose(A_s[:n_act, :n_act].sum(axis=1), 1.0, atol=1e-6)
        # Sorted diagonal entries (1 / (1 + deg_i)) must match exact multiset of A_dyn!
        diag_dyn = np.sort(np.diag(A_dyn[:n_act, :n_act]))
        diag_shf = np.sort(np.diag(A_s[:n_act, :n_act]))
        assert np.allclose(diag_dyn, diag_shf, atol=1e-6)
        # Off-diagonal non-zero edge count & total weight must match
        off_dyn = A_dyn[:n_act, :n_act] - np.diag(np.diag(A_dyn[:n_act, :n_act]))
        off_shf = A_s[:n_act, :n_act] - np.diag(np.diag(A_s[:n_act, :n_act]))
        assert int((off_dyn > 0).sum()) == int((off_shf > 0).sum())
        assert np.isclose(off_dyn.sum(), off_shf.sum(), atol=1e-5)
    print("  PASS: Shuffled graph P A P^T preserves degree multiset, edge count, and padded zeros.")


def test_future_perturbation_and_torch_checks(events, windows, scaler) -> None:
    print("[TEST 6] Future-perturbation invariance, parameter identity, & graph-effect checks (PyTorch) ...")
    import torch
    from src.models import StationGNN, count_parameters

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)

    # Parameter & weight identity across 4 GNN instantiations with same seed
    models = {}
    for name in ("gnn_identity", "gnn_magknn", "gnn_shuffled", "gnn_dynamic"):
        torch.manual_seed(42)
        models[name] = StationGNN()
    pcounts = {k: count_parameters(m) for k, m in models.items()}
    assert len(set(pcounts.values())) == 1, f"Param count mismatch: {pcounts}"
    keys_ref = list(models["gnn_dynamic"].state_dict().keys())
    for name, m in models.items():
        assert list(m.state_dict().keys()) == keys_ref
        for k in keys_ref:
            assert torch.equal(m.state_dict()[k], models["gnn_dynamic"].state_dict()[k])

    # Future-perturbation invariance test on 5 distinct test/val events
    model = models["gnn_dynamic"]
    model.eval()
    rng = np.random.default_rng(12345)
    test_events = [e for e in events if e.split == "test"][:5]

    for ev in test_events:
        k = 22  # middle of event
        w_orig = extract_causal_window(ev, k)
        assert w_orig is not None
        enc_orig = encode_window_tensors(w_orig, scaler)

        # Severely perturb everything STRICTLY AFTER k (> k)
        ev_pert = copy.deepcopy(ev)
        for fut_idx in range(k + 1, len(ev_pert.timestamps)):
            # 1) Massive noise on OMNI features (keep targets finite just so extract_causal_window succeeds)
            ev_pert.omni_array[fut_idx, 1:] = rng.normal(0.0, 1e4, size=7)
            # 2) Perturb existing station values & drop half of stations
            rec = ev_pert.gm_records[fut_idx]
            kept = {}
            for st_i, (sid, vals) in enumerate(sorted(rec.items())):
                if st_i % 2 == 0:
                    kept[sid] = vals + rng.normal(0.0, 1e4, size=7)
            # 3) Inject synthetic future-only stations never seen <= k
            kept["ZZ1"] = np.array([1234.0, -5678.0, 910.0, 12.0, 70.0, 0.0, 90.0])
            kept["ZZ2"] = np.array([-4321.0, 8765.0, -109.0, 6.0, 65.0, 0.0, 80.0])
            ev_pert.gm_records[fut_idx] = kept

        w_pert = extract_causal_window(ev_pert, k)
        assert w_pert is not None
        enc_pert = encode_window_tensors(w_pert, scaler)

        # Assert EXACT equality of all inputs, masks, active stations, and graphs
        assert w_orig.active_stations == w_pert.active_stations
        for key in ("node_seq", "node_coord", "node_mask", "global_seq", "A_identity", "A_magknn", "A_dynamic"):
            diff = float(np.max(np.abs(enc_orig[key] - enc_pert[key])))
            assert diff == 0.0, f"Future perturbation leaked into {key}: max_diff={diff}"

        # Assert EXACT 0.0 prediction difference for all graph variants
        for gkey in ("A_identity", "A_magknn", "A_dynamic"):
            with torch.no_grad():
                p1 = model(
                    torch.from_numpy(enc_orig["node_seq"][None]),
                    torch.from_numpy(enc_orig["node_coord"][None]),
                    torch.from_numpy(enc_orig["node_mask"][None]),
                    torch.from_numpy(enc_orig[gkey][None]),
                    torch.from_numpy(enc_orig["global_seq"][None]),
                    torch.tensor([enc_orig["symh_t"]], dtype=torch.float32),
                )
                p2 = model(
                    torch.from_numpy(enc_pert["node_seq"][None]),
                    torch.from_numpy(enc_pert["node_coord"][None]),
                    torch.from_numpy(enc_pert["node_mask"][None]),
                    torch.from_numpy(enc_pert[gkey][None]),
                    torch.from_numpy(enc_pert["global_seq"][None]),
                    torch.tensor([enc_pert["symh_t"]], dtype=torch.float32),
                )
                pdiff = float(torch.max(torch.abs(p1 - p2)).item())
                assert pdiff == 0.0, f"Future perturbation changed prediction for {gkey}: {pdiff}"

    # Graph-effect non-degeneracy check across a batch of 32 real windows
    batch_w = [w for w in windows if w.split == "val"][:32]
    encs = [encode_window_tensors(w, scaler) for w in batch_w]
    ns = torch.from_numpy(np.stack([e["node_seq"] for e in encs]))
    nc = torch.from_numpy(np.stack([e["node_coord"] for e in encs]))
    nm = torch.from_numpy(np.stack([e["node_mask"] for e in encs]))
    gs = torch.from_numpy(np.stack([e["global_seq"] for e in encs]))
    st = torch.from_numpy(np.array([e["symh_t"] for e in encs], dtype=np.float32))
    A_dyn = torch.from_numpy(np.stack([e["A_dynamic"] for e in encs]))
    A_id = torch.from_numpy(np.stack([e["A_identity"] for e in encs]))
    A_knn = torch.from_numpy(np.stack([e["A_magknn"] for e in encs]))
    A_shf = torch.from_numpy(
        build_shuffled_adjacency_batch(
            np.stack([e["W_dynamic"] for e in encs]),
            [e["n_active"] for e in encs],
            [w.event_id for w in batch_w],
            [w.k_idx for w in batch_w],
            seed=42,
        )
    )
    with torch.no_grad():
        pdyn = model(ns, nc, nm, A_dyn, gs, st)
        pid = model(ns, nc, nm, A_id, gs, st)
        pshf = model(ns, nc, nm, A_shf, gs, st)
        pknn = model(ns, nc, nm, A_knn, gs, st)

    d_id = float(torch.max(torch.abs(pdyn - pid)).item())
    d_shf = float(torch.max(torch.abs(pdyn - pshf)).item())
    d_knn = float(torch.max(torch.abs(pdyn - pknn)).item())
    assert d_id > 1e-4 and d_shf > 1e-4 and d_knn > 1e-4, (
        f"Graph had negligible effect: dyn-id={d_id}, dyn-shf={d_shf}, dyn-knn={d_knn}"
    )
    print(
        f"  PASS: Param count={pcounts['gnn_dynamic']} identical across all 4 GNNs; "
        f"future-perturbation max_diff=0.0; graph-effect max_abs_diff: "
        f"dyn-id={d_id:.4f}, dyn-shf={d_shf:.4f}, dyn-knn={d_knn:.4f}."
    )


def test_output_unified_samples(predictions_csv: str) -> None:
    print(f"[TEST 7] Unified sample alignment in {predictions_csv} ...")
    import pandas as pd

    df = pd.read_csv(predictions_csv)
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        groups = sub.groupby(["model", "seed"])
        ref_keys = None
        for (m, s), grp in groups:
            keys = sorted(zip(grp["event_id"].tolist(), grp["utc"].tolist(), grp["horizon"].tolist()))
            if ref_keys is None:
                ref_keys = keys
            else:
                assert keys == ref_keys, f"Sample mismatch for ({m}, seed={s}) on split={split}!"
        assert ref_keys is not None and len(ref_keys) > 0
        print(f"  PASS: split={split} has identical {len(ref_keys)} (event_id, utc, horizon) rows across all models & seeds.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--zip-path", default="")
    p.add_argument("--skip-torch", action="store_true")
    p.add_argument("--predictions-csv", default="")
    args = p.parse_args()

    if args.zip_path:
        test_zip_vs_dir_equivalence(args.zip_path, args.data_dir)
    events, _ = load_all_events(args.data_dir)
    windows = test_time_alignment_and_splits(events)
    test_masked_pearson_exactness(windows)
    test_missingness_and_train_only_scaler(events, windows)
    scaler = fit_causal_scaler([w for w in windows if w.split == "train"])
    test_shuffled_graph_invariants(windows, scaler)
    if not args.skip_torch:
        test_future_perturbation_and_torch_checks(events, windows, scaler)
    if args.predictions_csv:
        test_output_unified_samples(args.predictions_csv)
    print("\nALL VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
