"""Post-hoc station-influence, high-latitude concentration, S1-S4 polarity, and LRV audit diagnostics.

Strictly additive post-hoc diagnostic module: does NOT modify primary results or model protocols.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .io_data import apply_common_mode_removal
from .network import (
    DEFAULT_MIN_COMMON,
    DEFAULT_WINDOW,
    HIGH_MLAT_MIN,
    LOW_MLAT_MAX,
    compute_topology_from_corr,
    compute_window_correlation,
    compute_window_correlation_leave_one_peak_out,
)
from .stats import event_bootstrap_ci, event_sign_permutation_pvalue


@dataclass(frozen=True)
class HourGraphCache:
    """Precomputed r>=0.7 adjacency and valid-pair counts for fast exact LOSO and concentration."""

    t_idx: int
    n_stations: int
    active_mask: np.ndarray  # (N,) bool
    n_edges: int
    n_poss: int
    n_edges_hl: int
    n_poss_hl: int
    n_high_active: int
    n_low_active: int
    # Per-station incident counts (0 when station is inactive)
    deg_all: np.ndarray  # (N,) int
    deg_valid: np.ndarray  # (N,) int
    deg_hl: np.ndarray  # (N,) int (edges to opposite band: H->L or L->H; 0 for mid-lat)
    deg_valid_hl: np.ndarray  # (N,) int


def build_hour_graph_cache(
    dH_raw: np.ndarray,
    mlat: np.ndarray,
    t_indices: Sequence[int],
    window: int = DEFAULT_WINDOW,
    min_common: int = DEFAULT_MIN_COMMON,
    threshold: float = 0.7,
) -> dict[int, HourGraphCache]:
    """Compute original r>=0.7 adjacency and valid-pair incident counts for each requested hour."""
    n_s = int(dH_raw.shape[1])
    abs_mlat = np.abs(mlat)
    is_high_all = np.isfinite(abs_mlat) & (abs_mlat >= HIGH_MLAT_MIN)
    is_low_all = np.isfinite(abs_mlat) & (abs_mlat < LOW_MLAT_MAX)

    cache: dict[int, HourGraphCache] = {}
    for t in sorted(set(int(x) for x in t_indices)):
        if t < window:
            continue
        win = dH_raw[t - window + 1 : t + 1]
        wres = compute_window_correlation(win, min_common=min_common)

        active_mask = np.zeros(n_s, dtype=bool)
        deg_all = np.zeros(n_s, dtype=np.int32)
        deg_valid = np.zeros(n_s, dtype=np.int32)
        deg_hl = np.zeros(n_s, dtype=np.int32)
        deg_valid_hl = np.zeros(n_s, dtype=np.int32)

        act = wres.active_idx
        if act.size == 0:
            cache[t] = HourGraphCache(
                t_idx=t,
                n_stations=n_s,
                active_mask=active_mask,
                n_edges=0,
                n_poss=0,
                n_edges_hl=0,
                n_poss_hl=0,
                n_high_active=0,
                n_low_active=0,
                deg_all=deg_all,
                deg_valid=deg_valid,
                deg_hl=deg_hl,
                deg_valid_hl=deg_valid_hl,
            )
            continue

        active_mask[act] = True
        vp = wres.valid_pair
        adj = vp & (wres.corr >= threshold)

        is_h = is_high_all[act]
        is_l = is_low_all[act]

        n_poss = int(vp.sum() // 2)
        n_edges = int(adj.sum() // 2)

        hl_mask = np.outer(is_h, is_l)
        n_poss_hl = int((vp & hl_mask).sum())
        n_edges_hl = int((adj & hl_mask).sum())

        deg_all[act] = adj.sum(axis=1).astype(np.int32)
        deg_valid[act] = vp.sum(axis=1).astype(np.int32)

        # Cross-lat incident edges & valid pairs:
        # For High nodes: count edges/valid pairs to Low nodes; for Low nodes: to High nodes; Mid: 0
        if np.any(is_h) and np.any(is_l):
            h_idx = act[is_h]
            l_idx = act[is_l]
            deg_hl[h_idx] = adj[np.ix_(is_h, is_l)].sum(axis=1).astype(np.int32)
            deg_valid_hl[h_idx] = vp[np.ix_(is_h, is_l)].sum(axis=1).astype(np.int32)
            deg_hl[l_idx] = adj[np.ix_(is_l, is_h)].sum(axis=1).astype(np.int32)
            deg_valid_hl[l_idx] = vp[np.ix_(is_l, is_h)].sum(axis=1).astype(np.int32)

        cache[t] = HourGraphCache(
            t_idx=t,
            n_stations=n_s,
            active_mask=active_mask,
            n_edges=n_edges,
            n_poss=n_poss,
            n_edges_hl=n_edges_hl,
            n_poss_hl=n_poss_hl,
            n_high_active=int(is_h.sum()),
            n_low_active=int(is_l.sum()),
            deg_all=deg_all,
            deg_valid=deg_valid,
            deg_hl=deg_hl,
            deg_valid_hl=deg_valid_hl,
        )
    return cache


def compute_loso_station_influence(
    cache: dict[int, HourGraphCache],
    codes: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    mlat: np.ndarray,
    mlon: np.ndarray,
    events_df: pd.DataFrame,
    quiet_controls_df: pd.DataFrame,
    at_risk_controls_df: pd.DataFrame,
    pre_lags: Sequence[int] = (-3, -2, -1),
    far_lags: Sequence[int] = tuple(range(-24, -14)),
    n_boot: int = 2000,
    n_perm: int = 2000,
    seed: int = 20261223,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact Leave-One-Station-Out (LOSO) influence analysis across all N stations.

    For each evaluation hour t, removes station k from the original r>=0.7 adjacency and
    valid-pair mask (bit-for-bit identical to excluding station k before correlation) and
    recomputes event-level DiD and pre-level shifts for total edge density (rho) and
    cross-latitude normalized density (rho_hl) on both quiet and at-risk 49-pair controls.
    """
    n_s = int(codes.shape[0])
    event_ids = events_df["event_id"].to_numpy(dtype=np.int64)
    storm_ts = events_df["t_idx"].to_numpy(dtype=np.int64)

    q_map = dict(
        zip(
            quiet_controls_df["event_id"].astype(int),
            quiet_controls_df["control_t_idx"].astype(int),
        )
    )
    ar_map = dict(
        zip(
            at_risk_controls_df["event_id"].astype(int),
            at_risk_controls_df["control_t_idx"].astype(int),
        )
    )
    quiet_ts = np.array([q_map[int(e)] for e in event_ids], dtype=np.int64)
    at_risk_ts = np.array([ar_map[int(e)] for e in event_ids], dtype=np.int64)

    # Precompute hour-level arrays: orig scalar + LOSO (N,) vector for rho and rho_hl
    rho_orig: dict[int, float] = {}
    rho_hl_orig: dict[int, float] = {}
    rho_loso: dict[int, np.ndarray] = {}
    rho_hl_loso: dict[int, np.ndarray] = {}

    for t, hc in cache.items():
        rho_orig[t] = (hc.n_edges / hc.n_poss) if hc.n_poss > 0 else np.nan
        rho_hl_orig[t] = (hc.n_edges_hl / hc.n_poss_hl) if hc.n_poss_hl > 0 else np.nan

        p_minus = hc.n_poss - hc.deg_valid
        e_minus = hc.n_edges - hc.deg_all
        rho_loso[t] = np.where(p_minus > 0, e_minus / np.maximum(p_minus, 1), np.nan)

        phl_minus = hc.n_poss_hl - hc.deg_valid_hl
        ehl_minus = hc.n_edges_hl - hc.deg_hl
        rho_hl_loso[t] = np.where(phl_minus > 0, ehl_minus / np.maximum(phl_minus, 1), np.nan)

    def _window_orig(centers: np.ndarray, lags: Sequence[int], lookup: dict[int, float]) -> np.ndarray:
        out = np.full(centers.size, np.nan, dtype=np.float64)
        for i, c in enumerate(centers):
            vals = [lookup.get(int(c) + int(lg), np.nan) for lg in lags]
            arr = np.asarray(vals, dtype=np.float64)
            if np.any(np.isfinite(arr)):
                out[i] = float(np.nanmean(arr))
        return out

    def _window_loso(
        centers: np.ndarray, lags: Sequence[int], lookup: dict[int, np.ndarray]
    ) -> np.ndarray:
        # Returns (E, N) matrix
        mat = np.full((centers.size, n_s), np.nan, dtype=np.float64)
        for i, c in enumerate(centers):
            stack = np.full((len(lags), n_s), np.nan, dtype=np.float64)
            for j, lg in enumerate(lags):
                arr = lookup.get(int(c) + int(lg))
                if arr is not None:
                    stack[j] = arr
            finite = np.isfinite(stack)
            cnt = finite.sum(axis=0)
            s = np.where(finite, stack, 0.0).sum(axis=0)
            mat[i] = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        return mat

    # Original event-level deltas & DiDs
    s_rho_pre_0 = _window_orig(storm_ts, pre_lags, rho_orig)
    s_rho_far_0 = _window_orig(storm_ts, far_lags, rho_orig)
    q_rho_pre_0 = _window_orig(quiet_ts, pre_lags, rho_orig)
    q_rho_far_0 = _window_orig(quiet_ts, far_lags, rho_orig)
    ar_rho_pre_0 = _window_orig(at_risk_ts, pre_lags, rho_orig)
    ar_rho_far_0 = _window_orig(at_risk_ts, far_lags, rho_orig)

    s_hl_pre_0 = _window_orig(storm_ts, pre_lags, rho_hl_orig)
    s_hl_far_0 = _window_orig(storm_ts, far_lags, rho_hl_orig)
    q_hl_pre_0 = _window_orig(quiet_ts, pre_lags, rho_hl_orig)
    q_hl_far_0 = _window_orig(quiet_ts, far_lags, rho_hl_orig)
    ar_hl_pre_0 = _window_orig(at_risk_ts, pre_lags, rho_hl_orig)
    ar_hl_far_0 = _window_orig(at_risk_ts, far_lags, rho_hl_orig)

    orig_quiet_did_rho = (s_rho_pre_0 - s_rho_far_0) - (q_rho_pre_0 - q_rho_far_0)
    orig_ar_did_rho = (s_rho_pre_0 - s_rho_far_0) - (ar_rho_pre_0 - ar_rho_far_0)
    orig_quiet_did_hl = (s_hl_pre_0 - s_hl_far_0) - (q_hl_pre_0 - q_hl_far_0)
    orig_ar_did_hl = (s_hl_pre_0 - s_hl_far_0) - (ar_hl_pre_0 - ar_hl_far_0)
    orig_quiet_pre_hl = s_hl_pre_0 - q_hl_pre_0

    # LOSO (E, N) matrices
    s_rho_pre = _window_loso(storm_ts, pre_lags, rho_loso)
    s_rho_far = _window_loso(storm_ts, far_lags, rho_loso)
    q_rho_pre = _window_loso(quiet_ts, pre_lags, rho_loso)
    q_rho_far = _window_loso(quiet_ts, far_lags, rho_loso)
    ar_rho_pre = _window_loso(at_risk_ts, pre_lags, rho_loso)
    ar_rho_far = _window_loso(at_risk_ts, far_lags, rho_loso)

    s_hl_pre = _window_loso(storm_ts, pre_lags, rho_hl_loso)
    s_hl_far = _window_loso(storm_ts, far_lags, rho_hl_loso)
    q_hl_pre = _window_loso(quiet_ts, pre_lags, rho_hl_loso)
    q_hl_far = _window_loso(quiet_ts, far_lags, rho_hl_loso)
    ar_hl_pre = _window_loso(at_risk_ts, pre_lags, rho_hl_loso)
    ar_hl_far = _window_loso(at_risk_ts, far_lags, rho_hl_loso)

    # Active rates across evaluation hour sets
    def _active_rate(centers: np.ndarray, lags: Sequence[int]) -> np.ndarray:
        hits = np.zeros(n_s, dtype=np.int64)
        total = 0
        for c in centers:
            for lg in lags:
                hc = cache.get(int(c) + int(lg))
                if hc is not None:
                    hits += hc.active_mask.astype(np.int64)
                    total += 1
        return hits / max(total, 1)

    act_storm_pre = _active_rate(storm_ts, pre_lags)
    act_storm_far = _active_rate(storm_ts, far_lags)
    act_quiet_pre = _active_rate(quiet_ts, pre_lags)
    act_all_eval = np.mean([hc.active_mask for hc in cache.values()], axis=0) if cache else np.zeros(n_s)

    orig_means = {
        "quiet_did_rho": float(np.nanmean(orig_quiet_did_rho)),
        "ar_did_rho": float(np.nanmean(orig_ar_did_rho)),
        "quiet_did_hl": float(np.nanmean(orig_quiet_did_hl)),
        "ar_did_hl": float(np.nanmean(orig_ar_did_hl)),
        "quiet_pre_hl": float(np.nanmean(orig_quiet_pre_hl)),
    }

    rows: list[dict[str, object]] = []
    abs_mlat = np.abs(mlat)
    for k in range(n_s):
        band = (
            "high_ge60"
            if abs_mlat[k] >= HIGH_MLAT_MIN
            else ("low_lt40" if abs_mlat[k] < LOW_MLAT_MAX else "mid_40_60")
        )
        q_did_r = (s_rho_pre[:, k] - s_rho_far[:, k]) - (q_rho_pre[:, k] - q_rho_far[:, k])
        ar_did_r = (s_rho_pre[:, k] - s_rho_far[:, k]) - (ar_rho_pre[:, k] - ar_rho_far[:, k])
        q_did_h = (s_hl_pre[:, k] - s_hl_far[:, k]) - (q_hl_pre[:, k] - q_hl_far[:, k])
        ar_did_h = (s_hl_pre[:, k] - s_hl_far[:, k]) - (ar_hl_pre[:, k] - ar_hl_far[:, k])
        q_pre_h = s_hl_pre[:, k] - q_hl_pre[:, k]

        qr_m, _, qr_lo, qr_hi = event_bootstrap_ci(q_did_r, n_boot=n_boot, seed=seed + k * 10 + 1)
        qr_p, _ = event_sign_permutation_pvalue(q_did_r, n_perm=n_perm, seed=seed + k * 10 + 2)

        ar_m, _, ar_lo, ar_hi = event_bootstrap_ci(ar_did_r, n_boot=n_boot, seed=seed + k * 10 + 3)
        ar_p, _ = event_sign_permutation_pvalue(ar_did_r, n_perm=n_perm, seed=seed + k * 10 + 4)

        qh_m, _, qh_lo, qh_hi = event_bootstrap_ci(q_did_h, n_boot=n_boot, seed=seed + k * 10 + 5)
        qh_p, _ = event_sign_permutation_pvalue(q_did_h, n_perm=n_perm, seed=seed + k * 10 + 6)

        ah_m, _, ah_lo, ah_hi = event_bootstrap_ci(ar_did_h, n_boot=n_boot, seed=seed + k * 10 + 7)
        ah_p, _ = event_sign_permutation_pvalue(ar_did_h, n_perm=n_perm, seed=seed + k * 10 + 8)

        qph_m, _, _, _ = event_bootstrap_ci(q_pre_h, n_boot=n_boot, seed=seed + k * 10 + 9)
        qph_p, _ = event_sign_permutation_pvalue(q_pre_h, n_perm=n_perm, seed=seed + k * 10 + 10)

        # Max single-event shift in quiet DiD when dropping station k
        ev_shift_r = q_did_r - orig_quiet_did_rho
        ev_shift_h = q_did_h - orig_quiet_did_hl
        if np.any(np.isfinite(ev_shift_r)):
            idx_max_r = int(np.nanargmax(np.abs(ev_shift_r)))
            max_ev_shift_r = float(ev_shift_r[idx_max_r])
            max_ev_id_r = int(event_ids[idx_max_r])
        else:
            max_ev_shift_r = np.nan
            max_ev_id_r = -1

        if np.any(np.isfinite(ev_shift_h)):
            idx_max_h = int(np.nanargmax(np.abs(ev_shift_h)))
            max_ev_shift_h = float(ev_shift_h[idx_max_h])
            max_ev_id_h = int(event_ids[idx_max_h])
        else:
            max_ev_shift_h = np.nan
            max_ev_id_h = -1

        rows.append(
            {
                "code": str(codes[k]),
                "mlat": float(mlat[k]),
                "mlon": float(mlon[k]),
                "lat": float(lat[k]),
                "lon": float(lon[k]),
                "band": band,
                "active_rate_all_eval_hours": float(act_all_eval[k]),
                "active_rate_storm_pre3": float(act_storm_pre[k]),
                "active_rate_storm_far": float(act_storm_far[k]),
                "active_rate_quiet_pre3": float(act_quiet_pre[k]),
                "quiet_did_rho_loso": qr_m,
                "quiet_did_rho_ci95_lo": qr_lo,
                "quiet_did_rho_ci95_hi": qr_hi,
                "quiet_did_rho_perm_p": qr_p,
                "delta_quiet_did_rho": qr_m - orig_means["quiet_did_rho"],
                "max_single_event_shift_rho": max_ev_shift_r,
                "max_single_event_id_rho": max_ev_id_r,
                "at_risk_did_rho_loso": ar_m,
                "at_risk_did_rho_ci95_lo": ar_lo,
                "at_risk_did_rho_ci95_hi": ar_hi,
                "at_risk_did_rho_perm_p": ar_p,
                "delta_at_risk_did_rho": ar_m - orig_means["ar_did_rho"],
                "quiet_did_rho_hl_loso": qh_m,
                "quiet_did_rho_hl_ci95_lo": qh_lo,
                "quiet_did_rho_hl_ci95_hi": qh_hi,
                "quiet_did_rho_hl_perm_p": qh_p,
                "delta_quiet_did_rho_hl": qh_m - orig_means["quiet_did_hl"],
                "quiet_pre_diff_rho_hl_loso": qph_m,
                "quiet_pre_diff_rho_hl_perm_p": qph_p,
                "delta_quiet_pre_diff_rho_hl": qph_m - orig_means["quiet_pre_hl"],
                "max_single_event_shift_rho_hl": max_ev_shift_h,
                "max_single_event_id_rho_hl": max_ev_id_h,
                "at_risk_did_rho_hl_loso": ah_m,
                "at_risk_did_rho_hl_ci95_lo": ah_lo,
                "at_risk_did_rho_hl_ci95_hi": ah_hi,
                "at_risk_did_rho_hl_perm_p": ah_p,
                "delta_at_risk_did_rho_hl": ah_m - orig_means["ar_did_hl"],
            }
        )

    per_station_df = pd.DataFrame(rows)

    # Compact summary of influence ranges and most influential station for each metric
    sum_rows = []
    for metric_name, orig_val, val_col, delta_col in (
        ("quiet_did_edge_density", orig_means["quiet_did_rho"], "quiet_did_rho_loso", "delta_quiet_did_rho"),
        ("at_risk_did_edge_density", orig_means["ar_did_rho"], "at_risk_did_rho_loso", "delta_at_risk_did_rho"),
        ("quiet_did_cross_lat_rho_hl", orig_means["quiet_did_hl"], "quiet_did_rho_hl_loso", "delta_quiet_did_rho_hl"),
        ("quiet_pre_diff_cross_lat_rho_hl", orig_means["quiet_pre_hl"], "quiet_pre_diff_rho_hl_loso", "delta_quiet_pre_diff_rho_hl"),
        ("at_risk_did_cross_lat_rho_hl", orig_means["ar_did_hl"], "at_risk_did_rho_hl_loso", "delta_at_risk_did_rho_hl"),
    ):
        vals = per_station_df[val_col].to_numpy(dtype=np.float64)
        deltas = per_station_df[delta_col].to_numpy(dtype=np.float64)
        i_min = int(np.nanargmin(vals))
        i_max = int(np.nanargmax(vals))
        i_abs = int(np.nanargmax(np.abs(deltas)))
        sum_rows.append(
            {
                "metric": metric_name,
                "orig_68station_estimate": orig_val,
                "loso_min": float(vals[i_min]),
                "loso_min_station": str(per_station_df.iloc[i_min]["code"]),
                "loso_max": float(vals[i_max]),
                "loso_max_station": str(per_station_df.iloc[i_max]["code"]),
                "loso_range_width": float(vals[i_max] - vals[i_min]),
                "max_abs_delta_from_orig": float(np.abs(deltas[i_abs])),
                "signed_delta_at_max_abs": float(deltas[i_abs]),
                "most_influential_station": str(per_station_df.iloc[i_abs]["code"]),
                "most_influential_station_band": str(per_station_df.iloc[i_abs]["band"]),
                "most_influential_loso_value": float(vals[i_abs]),
            }
        )
    summary_df = pd.DataFrame(sum_rows)
    return per_station_df, summary_df


def compute_pre3_highlat_concentration(
    cache: dict[int, HourGraphCache],
    codes: np.ndarray,
    mlat: np.ndarray,
    events_df: pd.DataFrame,
    quiet_controls_df: pd.DataFrame,
    pre_lags: Sequence[int] = (-3, -2, -1),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify single-high-latitude-station concentration of cross-latitude edges in [-3..-1]h.

    Separates zero-edge windows explicitly (`has_hl_edges=False`, `max_high_share=NaN`) and
    computes both 3-hour pooled event-window metrics and individual pre-hour metrics for both
    the 49 storm events and 49 matched quiet controls.
    """
    high_idx = np.flatnonzero(np.isfinite(mlat) & (np.abs(mlat) >= HIGH_MLAT_MIN))
    lrv_matches = np.flatnonzero(codes == "LRV")
    lrv_idx = int(lrv_matches[0]) if lrv_matches.size > 0 else -1

    q_map = dict(
        zip(
            quiet_controls_df["event_id"].astype(int),
            quiet_controls_df["control_t_idx"].astype(int),
        )
    )

    def _summarize_counts(hl_counts_by_high: np.ndarray, total_hl: int, lrv_cnt: int) -> dict[str, object]:
        if total_hl <= 0:
            return {
                "has_hl_edges": False,
                "n_hl_edges": 0,
                "max_high_hl_edges": 0,
                "max_high_share": np.nan,
                "top_high_code": "",
                "n_tied_top_high": 0,
                "all_on_one_station": False,
                "lrv_hl_edges": 0,
                "lrv_hl_share": np.nan,
                "lrv_is_top": False,
            }
        max_c = int(np.max(hl_counts_by_high))
        top_pos = np.flatnonzero(hl_counts_by_high == max_c)
        top_codes = sorted(str(codes[high_idx[p]]) for p in top_pos)
        share = float(max_c / total_hl)
        return {
            "has_hl_edges": True,
            "n_hl_edges": int(total_hl),
            "max_high_hl_edges": max_c,
            "max_high_share": share,
            "top_high_code": ";".join(top_codes),
            "n_tied_top_high": int(len(top_codes)),
            "all_on_one_station": bool(max_c == total_hl),
            "lrv_hl_edges": int(lrv_cnt),
            "lrv_hl_share": float(lrv_cnt / total_hl),
            "lrv_is_top": bool("LRV" in top_codes),
        }

    event_rows: list[dict[str, object]] = []
    hour_rows: list[dict[str, object]] = []

    for _, ev in events_df.iterrows():
        eid = int(ev["event_id"])
        for group_name, center_t in (("storm", int(ev["t_idx"])), ("quiet_control", q_map[eid])):
            pooled_counts = np.zeros(high_idx.size, dtype=np.int64)
            pooled_total_hl = 0
            pooled_lrv = 0
            n_high_list = []
            n_low_list = []
            lrv_active_hrs = 0

            for lg in pre_lags:
                t = center_t + int(lg)
                hc = cache.get(t)
                if hc is None:
                    continue
                n_high_list.append(hc.n_high_active)
                n_low_list.append(hc.n_low_active)
                if lrv_idx >= 0 and hc.active_mask[lrv_idx]:
                    lrv_active_hrs += 1

                h_counts = hc.deg_hl[high_idx].astype(np.int64)
                lrv_c = int(hc.deg_hl[lrv_idx]) if lrv_idx >= 0 else 0
                pooled_counts += h_counts
                pooled_total_hl += hc.n_edges_hl
                pooled_lrv += lrv_c

                h_info = _summarize_counts(h_counts, hc.n_edges_hl, lrv_c)
                hour_rows.append(
                    {
                        "group": group_name,
                        "event_id": eid,
                        "lag_h": int(lg),
                        "t_idx": t,
                        "n_high_active": hc.n_high_active,
                        "n_low_active": hc.n_low_active,
                        "lrv_active": bool(lrv_idx >= 0 and hc.active_mask[lrv_idx]),
                        **h_info,
                    }
                )

            p_info = _summarize_counts(pooled_counts, pooled_total_hl, pooled_lrv)
            event_rows.append(
                {
                    "group": group_name,
                    "event_id": eid,
                    "center_t_idx": center_t,
                    "event_time_start_utc": ev["time_start_utc"],
                    "mean_n_high_active_pre3": float(np.mean(n_high_list)) if n_high_list else np.nan,
                    "min_n_high_active_pre3": int(np.min(n_high_list)) if n_high_list else 0,
                    "mean_n_low_active_pre3": float(np.mean(n_low_list)) if n_low_list else np.nan,
                    "lrv_active_hours_of_3": lrv_active_hrs,
                    **p_info,
                }
            )

    events_conc_df = pd.DataFrame(event_rows)
    hours_conc_df = pd.DataFrame(hour_rows)

    summary_rows = []
    for unit_name, df_u in (("event_3h_pooled", events_conc_df), ("single_pre_hour", hours_conc_df)):
        for grp in ("storm", "quiet_control"):
            sub = df_u[df_u["group"] == grp]
            with_e = sub[sub["has_hl_edges"] == True]  # noqa: E712
            zero_e = sub[sub["has_hl_edges"] == False]  # noqa: E712
            shares = with_e["max_high_share"].to_numpy(dtype=np.float64)
            lrv_sh = with_e["lrv_hl_share"].to_numpy(dtype=np.float64)
            n_hi_col = "mean_n_high_active_pre3" if unit_name == "event_3h_pooled" else "n_high_active"
            summary_rows.append(
                {
                    "aggregation_unit": unit_name,
                    "group": grp,
                    "n_windows_total": int(len(sub)),
                    "n_windows_with_hl_edges": int(len(with_e)),
                    "n_windows_zero_hl_edges": int(len(zero_e)),
                    "frac_windows_with_hl_edges": float(len(with_e) / max(len(sub), 1)),
                    "median_max_high_share_given_edges": float(np.median(shares)) if shares.size else np.nan,
                    "q25_max_high_share_given_edges": float(np.quantile(shares, 0.25)) if shares.size else np.nan,
                    "q75_max_high_share_given_edges": float(np.quantile(shares, 0.75)) if shares.size else np.nan,
                    "mean_max_high_share_given_edges": float(np.mean(shares)) if shares.size else np.nan,
                    "n_all_on_one_station": int(with_e["all_on_one_station"].sum()),
                    "frac_all_on_one_given_edges": float(with_e["all_on_one_station"].mean())
                    if len(with_e)
                    else np.nan,
                    "n_lrv_is_top_given_edges": int(with_e["lrv_is_top"].sum()),
                    "frac_lrv_is_top_given_edges": float(with_e["lrv_is_top"].mean())
                    if len(with_e)
                    else np.nan,
                    "median_lrv_hl_share_given_edges": float(np.median(lrv_sh)) if lrv_sh.size else np.nan,
                    "mean_lrv_hl_share_given_edges": float(np.mean(lrv_sh)) if lrv_sh.size else np.nan,
                    "mean_n_high_active": float(sub[n_hi_col].mean()) if len(sub) else np.nan,
                    "median_n_high_active": float(sub[n_hi_col].median()) if len(sub) else np.nan,
                }
            )

    return events_conc_df, pd.DataFrame(summary_rows)


def compute_s1_s4_lrv_l1o_and_polarity(
    time: np.ndarray,
    dH_raw: np.ndarray,
    dH_cmr_mean: np.ndarray,
    codes: np.ndarray,
    mlat: np.ndarray,
    snapshot_summary_df: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    min_common: int = DEFAULT_MIN_COMMON,
    threshold: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute S1-S4 original, drop-LRV, L1O, L1O+drop-LRV, CMR, and opposite-polarity diagnostics,
    plus S2 final-hour dH sign distribution summary by latitude band.
    """
    lrv_matches = np.flatnonzero(codes == "LRV")
    lrv_idx = int(lrv_matches[0]) if lrv_matches.size > 0 else -1
    keep_no_lrv = np.arange(codes.shape[0]) != lrv_idx

    abs_mlat = np.abs(mlat)
    is_high_all = np.isfinite(abs_mlat) & (abs_mlat >= HIGH_MLAT_MIN)
    is_low_all = np.isfinite(abs_mlat) & (abs_mlat < LOW_MLAT_MAX)

    def _extract_stats(wres, mlat_sub: np.ndarray, codes_sub: np.ndarray) -> dict[str, object]:
        topo = compute_topology_from_corr(wres, mlat=mlat_sub, threshold=threshold)
        vp = wres.valid_pair
        r = wres.corr
        act = wres.active_idx
        n_poss = int(vp.sum() // 2)

        is_h = np.isfinite(mlat_sub[act]) & (np.abs(mlat_sub[act]) >= HIGH_MLAT_MIN)
        is_l = np.isfinite(mlat_sub[act]) & (np.abs(mlat_sub[act]) < LOW_MLAT_MAX)
        hl_mask = np.outer(is_h, is_l)
        n_poss_hl = int((vp & hl_mask).sum())

        adj_pos = vp & (r >= threshold)
        adj_neg = vp & (r <= -threshold)
        adj_abs = vp & (np.abs(r) >= threshold)

        n_neg = int(adj_neg.sum() // 2)
        n_abs = int(adj_abs.sum() // 2)
        n_neg_hl = int((adj_neg & hl_mask).sum())
        n_abs_hl = int((adj_abs & hl_mask).sum())

        # High-lat endpoint breakdown for positive HL edges
        top_code = ""
        top_edges = 0
        lrv_edges = 0
        if int(topo["n_edges_hl"]) > 0 and np.any(is_h) and np.any(is_l):
            h_deg = adj_pos[np.ix_(is_h, is_l)].sum(axis=1)
            h_codes = codes_sub[act[is_h]]
            top_edges = int(np.max(h_deg))
            top_code = ";".join(sorted(str(c) for c, d in zip(h_codes, h_deg) if int(d) == top_edges))
            for c, d in zip(h_codes, h_deg):
                if str(c) == "LRV":
                    lrv_edges = int(d)

        return {
            "n_active": int(topo["n_active"]),
            "n_high": int(topo["n_high"]),
            "n_low": int(topo["n_low"]),
            "n_possible_edges": n_poss,
            "n_edges_pos_t70": int(topo["n_edges"]),
            "edge_density_pos_t70": float(topo["edge_density"]),
            "n_possible_hl": n_poss_hl,
            "n_edges_hl_pos_t70": int(topo["n_edges_hl"]),
            "rho_hl_pos_t70": float(topo["cross_lat_norm_density"]),
            "n_edges_neg_t70": n_neg,
            "edge_density_neg_t70": (n_neg / n_poss) if n_poss > 0 else np.nan,
            "n_edges_hl_neg_t70": n_neg_hl,
            "rho_hl_neg_t70": (n_neg_hl / n_poss_hl) if n_poss_hl > 0 else np.nan,
            "n_edges_abs_t70": n_abs,
            "edge_density_abs_t70": (n_abs / n_poss) if n_poss > 0 else np.nan,
            "n_edges_hl_abs_t70": n_abs_hl,
            "rho_hl_abs_t70": (n_abs_hl / n_poss_hl) if n_poss_hl > 0 else np.nan,
            "lrv_hl_pos_edges": lrv_edges,
            "lrv_hl_pos_share": (lrv_edges / int(topo["n_edges_hl"]))
            if int(topo["n_edges_hl"]) > 0
            else np.nan,
            "top_high_pos_code": top_code,
            "top_high_pos_edges": top_edges,
        }

    diag_rows: list[dict[str, object]] = []
    s2_sign_rows: list[dict[str, object]] = []

    for _, row in snapshot_summary_df.iterrows():
        sid = str(row["snapshot_id"])
        ti = int(row["t_idx"])
        ts_s = str(row["time_start_utc"])
        ts_e = str(row["time_end_utc"])
        dst_nt = float(row["dst_nt"])

        win_raw = dH_raw[ti - window + 1 : ti + 1]
        win_cmr = dH_cmr_mean[ti - window + 1 : ti + 1]

        # 1. Original 12h Raw
        w_orig = compute_window_correlation(win_raw, min_common=min_common)
        diag_rows.append(
            {
                "snapshot_id": sid,
                "t_idx": ti,
                "time_start_utc": ts_s,
                "time_end_utc": ts_e,
                "dst_nt": dst_nt,
                "variant": "original_12h_raw",
                "dropped_hour_utc_start": "",
                "dropped_median_abs_dh": np.nan,
                **_extract_stats(w_orig, mlat, codes),
            }
        )

        # 2. Drop LRV (12h Raw)
        w_nolrv = compute_window_correlation(win_raw[:, keep_no_lrv], min_common=min_common)
        diag_rows.append(
            {
                "snapshot_id": sid,
                "t_idx": ti,
                "time_start_utc": ts_s,
                "time_end_utc": ts_e,
                "dst_nt": dst_nt,
                "variant": "drop_LRV_12h_raw",
                "dropped_hour_utc_start": "",
                "dropped_median_abs_dh": np.nan,
                **_extract_stats(w_nolrv, mlat[keep_no_lrv], codes[keep_no_lrv]),
            }
        )

        # 3. Leave-1-peak-hour-out (11h, >=9 common, Raw)
        w_l1o, drop_s, drop_med = compute_window_correlation_leave_one_peak_out(win_raw, min_common=9)
        drop_t = ti - window + 1 + drop_s
        drop_ts = str(pd.Timestamp(np.datetime64(time[drop_t], "ns"), tz="UTC"))
        diag_rows.append(
            {
                "snapshot_id": sid,
                "t_idx": ti,
                "time_start_utc": ts_s,
                "time_end_utc": ts_e,
                "dst_nt": dst_nt,
                "variant": "l1o_11h_min9_raw",
                "dropped_hour_utc_start": drop_ts,
                "dropped_median_abs_dh": drop_med,
                **_extract_stats(w_l1o, mlat, codes),
            }
        )

        # 4. L1O + Drop LRV (same dropped peak hour on common time axis)
        keep_rows = np.arange(window) != drop_s
        w_l1o_nolrv = compute_window_correlation(win_raw[np.ix_(keep_rows, keep_no_lrv)], min_common=9)
        diag_rows.append(
            {
                "snapshot_id": sid,
                "t_idx": ti,
                "time_start_utc": ts_s,
                "time_end_utc": ts_e,
                "dst_nt": dst_nt,
                "variant": "l1o_plus_drop_LRV_11h_raw",
                "dropped_hour_utc_start": drop_ts,
                "dropped_median_abs_dh": drop_med,
                **_extract_stats(w_l1o_nolrv, mlat[keep_no_lrv], codes[keep_no_lrv]),
            }
        )

        # 5. CMR-mean (12h) & CMR-mean Drop LRV
        w_cmr = compute_window_correlation(win_cmr, min_common=min_common)
        diag_rows.append(
            {
                "snapshot_id": sid,
                "t_idx": ti,
                "time_start_utc": ts_s,
                "time_end_utc": ts_e,
                "dst_nt": dst_nt,
                "variant": "original_12h_cmr_mean",
                "dropped_hour_utc_start": "",
                "dropped_median_abs_dh": np.nan,
                **_extract_stats(w_cmr, mlat, codes),
            }
        )
        # Recompute CMR-mean cleanly without LRV
        win_cmr_nolrv = apply_common_mode_removal(win_raw[:, keep_no_lrv], mode="mean")
        w_cmr_nolrv = compute_window_correlation(win_cmr_nolrv, min_common=min_common)
        diag_rows.append(
            {
                "snapshot_id": sid,
                "t_idx": ti,
                "time_start_utc": ts_s,
                "time_end_utc": ts_e,
                "dst_nt": dst_nt,
                "variant": "drop_LRV_12h_cmr_mean",
                "dropped_hour_utc_start": "",
                "dropped_median_abs_dh": np.nan,
                **_extract_stats(w_cmr_nolrv, mlat[keep_no_lrv], codes[keep_no_lrv]),
            }
        )

        # S2 final-hour dH sign distribution summary across all valid stations and by latitude band
        if sid == "S2":
            dh_last = dH_raw[ti]
            mid_mask = np.isfinite(abs_mlat) & (abs_mlat >= LOW_MLAT_MAX) & (abs_mlat < HIGH_MLAT_MIN)
            band_masks = (
                ("all_stations", np.ones(codes.shape[0], dtype=bool)),
                ("high_abs_mlat_ge_60", is_high_all),
                ("mid_40_to_60", mid_mask),
                ("low_abs_mlat_lt_40", is_low_all),
            )
            for b_name, b_mask in band_masks:
                ok = b_mask & np.isfinite(dh_last)
                vals = dh_last[ok]
                c_ok = codes[ok]
                n_pos = int(np.sum(vals > 0))
                n_neg = int(np.sum(vals < 0))
                n_zero = int(np.sum(vals == 0))
                pos_codes = sorted(str(c) for c, v in zip(c_ok, vals) if v > 0)
                neg_codes = sorted(str(c) for c, v in zip(c_ok, vals) if v < 0)
                s2_sign_rows.append(
                    {
                        "snapshot_id": sid,
                        "t_idx": ti,
                        "time_start_utc": ts_s,
                        "time_end_utc": ts_e,
                        "band": b_name,
                        "n_valid_dh": int(vals.size),
                        "n_positive_dh": n_pos,
                        "n_negative_dh": n_neg,
                        "n_zero_dh": n_zero,
                        "frac_positive_dh": float(n_pos / vals.size) if vals.size else np.nan,
                        "median_dh_nt": float(np.median(vals)) if vals.size else np.nan,
                        "q25_dh_nt": float(np.quantile(vals, 0.25)) if vals.size else np.nan,
                        "q75_dh_nt": float(np.quantile(vals, 0.75)) if vals.size else np.nan,
                        "min_dh_nt": float(np.min(vals)) if vals.size else np.nan,
                        "max_dh_nt": float(np.max(vals)) if vals.size else np.nan,
                        "positive_station_codes_if_high": ";".join(pos_codes)
                        if b_name == "high_abs_mlat_ge_60"
                        else "",
                        "negative_station_codes_if_high": ";".join(neg_codes)
                        if b_name == "high_abs_mlat_ge_60"
                        else "",
                    }
                )

    return pd.DataFrame(diag_rows), pd.DataFrame(s2_sign_rows)


def compute_lrv_quality_and_neighbors(
    time: np.ndarray,
    B: np.ndarray,
    dH_raw: np.ndarray,
    codes: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    mlat: np.ndarray,
    mlon: np.ndarray,
    storm_pre_t_indices: Sequence[int],
    n_neighbors: int = 8,
) -> pd.DataFrame:
    """Neutral data-quality and neighbor-consistency audit for LRV and its nearest observatories.

    Strictly descriptive (no anomaly verdict or causal attribution).
    """
    lrv_matches = np.flatnonzero(codes == "LRV")
    if lrv_matches.size == 0:
        return pd.DataFrame()
    lrv_i = int(lrv_matches[0])

    # Great-circle distance to LRV (km)
    lat1, lon1 = np.deg2rad(lat[lrv_i]), np.deg2rad(lon[lrv_i])
    lat2, lon2 = np.deg2rad(lat), np.deg2rad(lon)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    dists = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    # Select LRV + nearest n_neighbors observatories (plus all active high-lat stations if not already included)
    nearest_order = np.argsort(dists)[: n_neighbors + 1]
    high_all = np.flatnonzero(np.abs(mlat) >= HIGH_MLAT_MIN)
    sel_idx = sorted(set(int(x) for x in nearest_order) | set(int(x) for x in high_all), key=lambda i: dists[i])

    m_12_21 = (time >= np.datetime64("2012-01-01T00", "h")) & (time <= np.datetime64("2021-12-31T23", "h"))
    m_22 = (time >= np.datetime64("2022-01-01T00", "h")) & (time <= np.datetime64("2022-12-31T23", "h"))
    m_23_24 = (time >= np.datetime64("2023-01-01T00", "h")) & (time <= np.datetime64("2024-12-31T23", "h"))
    m_may24 = (time >= np.datetime64("2024-05-09T00", "h")) & (time <= np.datetime64("2024-05-14T00", "h"))

    pre_mask = np.zeros(time.shape[0], dtype=bool)
    for t in storm_pre_t_indices:
        if 0 <= int(t) < time.shape[0]:
            pre_mask[int(t)] = True

    low_idx = np.flatnonzero(np.isfinite(mlat) & (np.abs(mlat) < LOW_MLAT_MAX))
    b_ok = np.all(np.isfinite(B), axis=2)

    def _pair_corr(x: np.ndarray, y: np.ndarray) -> float:
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) < 10:
            return np.nan
        xv, yv = x[m], y[m]
        if np.std(xv) < 1e-10 or np.std(yv) < 1e-10:
            return np.nan
        return float(np.corrcoef(xv, yv)[0, 1])

    def _mean_corr_to_low(s_idx: int, t_mask: np.ndarray) -> float:
        x = dH_raw[t_mask, s_idx]
        rs = [_pair_corr(x, dH_raw[t_mask, j]) for j in low_idx if j != s_idx]
        rs_f = [r for r in rs if np.isfinite(r)]
        return float(np.mean(rs_f)) if rs_f else np.nan

    rows = []
    for idx in sel_idx:
        dh_23_24 = dH_raw[m_23_24, idx]
        dh_fin = dh_23_24[np.isfinite(dh_23_24)]
        abs_m = abs(float(mlat[idx]))
        band = "high_ge60" if abs_m >= HIGH_MLAT_MIN else ("low_lt40" if abs_m < LOW_MLAT_MAX else "mid_40_60")
        rows.append(
            {
                "code": str(codes[idx]),
                "band": band,
                "dist_to_LRV_km": round(float(dists[idx]), 1),
                "abs_dmlat_to_LRV_deg": round(abs(float(mlat[idx]) - float(mlat[lrv_i])), 2),
                "lat": float(lat[idx]),
                "lon": float(lon[idx]),
                "mlat": float(mlat[idx]),
                "mlon": float(mlon[idx]),
                "cov_3comp_2012_2021": round(float(b_ok[m_12_21, idx].mean()), 4),
                "cov_3comp_2022": round(float(b_ok[m_22, idx].mean()), 4),
                "cov_3comp_2023_2024": round(float(b_ok[m_23_24, idx].mean()), 4),
                "dh_std_2023_2024_nt": round(float(np.std(dh_fin)), 2) if dh_fin.size else np.nan,
                "dh_q99_abs_2023_2024_nt": round(float(np.quantile(np.abs(dh_fin), 0.99)), 2)
                if dh_fin.size
                else np.nan,
                "dh_max_abs_2023_2024_nt": round(float(np.max(np.abs(dh_fin))), 2)
                if dh_fin.size
                else np.nan,
                "corr_with_LRV_2023_2024": round(
                    _pair_corr(dH_raw[m_23_24, idx], dH_raw[m_23_24, lrv_i]), 4
                ),
                "corr_with_LRV_storm_pre3": round(
                    _pair_corr(dH_raw[pre_mask, idx], dH_raw[pre_mask, lrv_i]), 4
                ),
                "corr_with_LRV_may2024": round(
                    _pair_corr(dH_raw[m_may24, idx], dH_raw[m_may24, lrv_i]), 4
                ),
                "mean_corr_to_lowlat_2023_2024": round(_mean_corr_to_low(idx, m_23_24), 4),
                "mean_corr_to_lowlat_storm_pre3": round(_mean_corr_to_low(idx, pre_mask), 4),
                "mean_corr_to_lowlat_may2024": round(_mean_corr_to_low(idx, m_may24), 4),
            }
        )
    return pd.DataFrame(rows)
