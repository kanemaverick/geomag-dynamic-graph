#!/usr/bin/env python3
"""Recompute forecast-only alarms and paired calendar diagnostics from frozen outputs."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRID = np.arange("2023-01-01", "2025-01-01", dtype="datetime64[h]")
IX = np.arange(59, len(GRID)-3)
SEEDS = (42, 123, 456)
GRAPHS = ("gnn_identity", "gnn_static_geo", "gnn_dynamic_perm", "gnn_dynamic_obs")
DYN, ID = GRAPHS[-1], GRAPHS[0]
REG = ("persistence", "ridge_dst_sw", "mlp_dst_sw", "nograph_station_gru") + GRAPHS
LIMITS = (-50, -100)
N = len(IX)
DRAW_SEED = 20261223


def need(ok, name):
    if not ok:
        raise ValueError(name)


def same(x, y, name, tol=0):
    a, b = np.asarray(x), np.asarray(y)
    need(a.shape == b.shape, name+" shape")
    if tol:
        np.testing.assert_allclose(a, b, rtol=0, atol=tol, err_msg=name)
    else:
        need(np.array_equal(a, b), name)


def clock(series):
    return pd.to_datetime(series, utc=True).dt.tz_localize(None).to_numpy()


def regular():
    # No target reconstruction from absolute errors. The full independent clock
    # supplies the 24-hour histories, including the left isolation period.
    ref = pd.read_csv(ROOT/"risk/predictions_test_2023_2024.csv.gz",
                      usecols=["time_start_utc", "dst_t", "quiet_24h_eligible"])
    same(clock(ref.time_start_utc), GRID, "reference hours")
    dst = ref.dst_t.to_numpy(float)
    need(np.isfinite(dst).all(), "missing reference")
    obs = dst[IX[:, None]+np.arange(4)]
    ready, events = [], []
    for q, count in zip(LIMITS, (50, 17)):
        low = dst <= q
        free = np.convolve(low.astype(int), np.ones(24, int), mode="valid") == 0
        ready.append(free[IX-23])
        event = np.flatnonzero(free[:-1] & low[24:])+24
        need(len(event) == count and np.all(np.diff(event) > 24), "events "+str(q))
        need(np.isin(event-1, IX).all(), "unscorable event")
        events.append(event)
    same(ready[0], ref.quiet_24h_eligible.to_numpy()[IX], "24h gate")
    pred = {}
    for g in pd.read_csv(ROOT/"model/final_test/predictions_test.csv.gz",
                         chunksize=N, float_precision="round_trip"):
        k = g.model.iloc[0], int(g.seed.iloc[0])
        need(g.model.nunique() == g.seed.nunique() == 1 and k not in pred, "duplicate series")
        same(clock(g.time_utc), GRID[IX], "issue clock")
        same(g[["obs_t", "obs_h1", "obs_h2", "obs_h3"]], obs, "truth")
        pred[k] = g[["pred_h1", "pred_h2", "pred_h3"]].to_numpy(float)
        need(np.isfinite(pred[k]).all(), "prediction")
    need(set(pred) == {(k,s) for k in REG+("obrien_mcpherron_2000",) for s in SEEDS}, "coverage")
    x = np.array([[pred[k,s] for s in SEEDS] for k in REG])
    x = np.concatenate([x, x.mean(axis=1, keepdims=True)], axis=1)
    return dst, obs[:, 1:], np.array(ready), events, x


def dispatch(times, flag, eligible=None):
    """Forecast-only rising edge by default. A supplied mask selects the old cooldown rule."""
    need(len(times) == len(flag) and np.all(np.diff(times) == 1), "non-contiguous issue clock")
    trigger = flag & (~np.r_[False, flag[:-1]] if eligible is None else eligible)
    last = times[0]-3
    issued = []
    for t in times[trigger]:
        if t-last >= 3:
            issued.append(int(t))
            last = t
    return issued


def match(issued, events):
    # All times are start labels. Adding one to both gives end-to-end lead.
    left, hits = set(events), {}
    for t in issued:
        for h in (1, 2, 3):
            if t+h in left:
                hits[t] = t+h
                left.remove(t+h)
                break
    return hits


def tests():
    t = np.arange(8)
    u = np.array([1,0,1,1,1,0,1,1], bool)
    # Suppressed edge at t=2 cannot be shifted to t=3. A continuous run
    # may be re-issued by the conventional gate, never by the uniform rule.
    need(dispatch(t,u) == [0,6], "first, suppression, no deferred issue")
    need(dispatch(t,u,np.ones(8,bool)) == [0,3,6], "cooldown")
    need(dispatch(t,np.array([1,0,0,1,0,1,0,0],bool)) == [0,3], "exact 3h")
    need(match([0,3,6,9],[0,3,7,11]) == {0:3,6:7,9:11}, "no same hour, one-to-one")
    need(match([0,3],[0,8]) == {}, "no late or distant match")


def count(scenario, model, q, ev, issued):
    pairs = match(issued, ev)
    leads = Counter(e-t for t,e in pairs.items())
    n = [leads[h] for h in (1,2,3)]
    return dict(scenario=scenario, model=model, threshold=q, n_events=len(ev),
                alerts=len(issued), hits=len(pairs), false_alarms=len(issued)-len(pairs),
                h1=n[0], h2=n[1], h3=n[2], early=n[1]+n[2])


def alarm_rows(scenario, signals, codes, events, ready=None):
    rows = []
    for j, q in enumerate(LIMITS):
        for model in GRAPHS:
            flag = signals[j, codes.index(model), -1].any(axis=1)
            issued = dispatch(IX, flag, None if ready is None else ready[j])
            rows.append(count(scenario, model, q, events[j], issued))
    return rows


def cooldown(signals, ready, events):
    tab = pd.read_csv(ROOT/"model/final_test/warning_at_risk_3h_cooldown_summary.csv")
    tab = tab[tab.seed_basis.str.startswith("ensemble")].set_index(["model","threshold_nT"])
    out = alarm_rows("regular", signals, REG, events, ready)
    for row in out:
        r = tab.loc[(row["model"], row["threshold"])]
        same([r.n_events,r.n_alerts,r.hits,r.false_alarms,r.lead_1h,r.lead_2h,r.lead_3h],
             [row[k] for k in ("n_events","alerts","hits","false_alarms","h1","h2","h3")], "regular gate")
    return out


def block_plan(ix):
    block = ix//168
    size = np.bincount(block)
    n = len(size)
    need(np.all(size[1:-1]==168) and size[0]==109, "block anchor")
    draws = np.random.default_rng(DRAW_SEED).integers(0, n, size=(5000,n))
    w = np.array([np.bincount(row, minlength=n) for row in draws], float)
    return block, w, np.einsum("ij,j->i", w, size, optimize=False)


def reduce_blocks(plan, a):
    b, w, _ = plan
    sums = np.zeros((w.shape[1],)+a.shape[1:], float)
    np.add.at(sums, b, a)
    return np.einsum("ij,j...->i...", w, sums, optimize=False)


def contrast(plan, errors, codes):
    values = []
    for model in (DYN,ID):
        sq = errors[codes.index(model)]**2
        need(np.isfinite(sq).all() and sq.shape == (N,3), "error arrays")
        r = np.sqrt(sq.mean(axis=0)).mean()
        bs = np.sqrt(reduce_blocks(plan, sq)/plan[2][:,None]).mean(axis=1)
        values.append(np.r_[r, bs])
    result = values[0]-values[1]
    # Independent sanity check of the first four draws: physically repeat the
    # selected origins. Equal weighting of unequal weekly means fails this test.
    weeks = [np.flatnonzero(IX//168==b) for b in range(105)]
    for i, draw in enumerate(np.random.default_rng(DRAW_SEED).integers(0,105,(4,105)),1):
        ix = np.concatenate([weeks[b] for b in draw])
        direct = [np.sqrt(np.mean(errors[codes.index(k),ix]**2,axis=0)).mean() for k in (DYN,ID)]
        same(direct[0]-direct[1],result[i],"paired draw by explicit row repetition",1e-10)
    return result


def summary(z):
    return np.r_[z[0], np.quantile(z[1:], [.025,.975])]


def ci_row(scenario, effect, regular_effect):
    vals = summary(effect)
    change = summary(effect-regular_effect) if scenario!="regular" else [np.nan]*3
    return dict(scenario=scenario,n_origins=N,blocks=105,draws=5000,seed=DRAW_SEED,
                dynamic_minus_identity=vals[0],lo=vals[1],hi=vals[2],
                change_vs_regular=change[0],change_lo=change[1],change_hi=change[2])


def compute(extras):
    tests()
    dst, y, ready, events, x = regular()
    signals = np.array([x <= q for q in LIMITS])
    alarms = alarm_rows("regular",signals,REG,events)
    old = cooldown(signals,ready,events)
    x32 = x[:,:3].astype("f4").mean(axis=1)
    compared = [(signals[j,-4:,-1]!=(x32[-4:]<=q)).sum() for j,q in enumerate(LIMITS)]
    print("Regular graph threshold bits changed by float32 averaging per threshold:",list(map(int,compared)))
    plan = block_plan(IX)
    need(plan[1].shape == (5000,105) and (IX//168==104).sum()==69, "105 calendar blocks")
    err = abs(x[:,-1]-y)
    base = contrast(plan,err,REG)
    effects = [ci_row("regular",base,base)]
    ref = pd.read_csv(ROOT/"state2/contrasts.csv")
    row = ref[(ref.target=="dst") & (ref.layer=="all") & (ref.control==ID)]
    same(row[["delta_rmse","delta_lo","delta_hi"]].to_numpy(float),summary(base)[None,:],
         "state2 regular paired interval",1e-9)
    for scenario in extras:
        from scenario_check import verify
        codes, flags, effect = verify(scenario, dst, y, events, signals, err, plan, base)
        alarms.extend(alarm_rows(scenario,flags,codes,events))
        effects.append(ci_row(scenario,effect,base))
    rates = []
    for mode, rows in (("rising",alarms),("regular_cooldown3",old)):
        for row in rows:
            rates.append(dict(rule=mode, **row,
                         far=row["false_alarms"]/row["alerts"] if row["alerts"] else np.nan))
    return {"common_alerts":pd.DataFrame(alarms), "common_rates":pd.DataFrame(rates),
            "common_graph":pd.DataFrame(effects)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="regenerate only the three audit CSVs")
    args = ap.parse_args()
    extras = [d for d in ("latency","blind") if (ROOT/d/"checksums.json").is_file()]
    need(extras==["latency","blind"], "missing sealed scenario evidence")
    for name,table in compute(extras).items():
        f = HERE/(name+".csv")
        if args.write:
            table.to_csv(f, index=False, na_rep="NA")
        pd.testing.assert_frame_equal(pd.read_csv(f), table, check_exact=False, rtol=0, atol=1e-11)
        print("PASS", f.name, len(table), "rows")
        if name != "common_rates":
            print(table[table.model==DYN].to_string(index=False) if name=="common_alerts"
                  else table.to_string(index=False))
    print("Scenarios",", ".join(["regular"]+extras),"on 17482 common origins, no refit")
