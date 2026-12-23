"""Derive predicted changes (including persistence = zero), aggregate error sums
and pooled centered cross products. No observed levels or error series leave the run.
The check subcommand uses the release files alone.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, paired_event_bootstrap  # noqa: E402

PHASES = ("all", "pre_impact", "post_impact")
COMPARISONS = [
    ("dynamic_minus_identity", "gnn_dynamic", "gnn_identity"),
    ("dynamic_minus_shuffled", "gnn_dynamic", "gnn_shuffled"),
    ("dynamic_minus_magknn", "gnn_dynamic", "gnn_magknn"),
    ("magknn_minus_identity", "gnn_magknn", "gnn_identity"),
    ("shuffled_minus_identity", "gnn_shuffled", "gnn_identity"),
    ("dynamic_minus_global_mlp", "gnn_dynamic", "global_mlp"),
    ("identity_minus_global_mlp", "gnn_identity", "global_mlp"),
    ("dynamic_minus_persistence", "gnn_dynamic", "persistence"),
]

SANITIZE = [
    (re.compile(r"C:[\\/]+Users[\\/]+[^\\/\s\"']+[\\/]+GeomagShort-20261223", re.I), "<WORKDIR>"),
    (re.compile(r"Host: [^ ]+"), "Host: <HOST>"),
    (re.compile(r'"host": "[^"]*"' ), '"host": "<HOST>"'),
]


def sanitize_text(s: str) -> str:
    for pat, rep in SANITIZE:
        s = pat.sub(rep, s)
    return s


def build(args) -> None:
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(args.internal_predictions, keep_default_na=False)
    df["signed_error"] = df["y_pred"] - df["y_true"]

    # Forecast levels and errors together would disclose the observed target.
    keys = ["split","event_id","utc","horizon"]
    anchor = df.loc[df.model=="persistence", keys+["y_pred"]].rename(columns={"y_pred":"anchor"})
    pts = df.merge(anchor, on=keys, validate="many_to_one", how="left")
    pts["forecast_delta_nT"] = pts.y_pred - pts.anchor
    assert np.isfinite(pts.forecast_delta_nT).all()
    assert np.allclose(pts.forecast_delta_nT + pts.anchor, df.y_pred, atol=1e-11, rtol=0)
    cols = ["model","seed","split","event_id","event_name","year","utc","phase",
            "n_active_nodes","n_edges_graph","horizon","forecast_delta_nT"]
    pts[cols].to_csv(os.path.join(out,"predictions_delta_all_seeds.csv"),index=False)
    corr = []
    for phase in PHASES:
        part = df if phase=="all" else df[df.phase==phase]
        for key,g in part.groupby(["split","model","seed","horizon"]):
            x = g.y_true - g.y_true.mean()
            y = g.y_pred - g.y_pred.mean()
            corr.append((*key,phase,len(g),(x*x).sum(),(y*y).sum(),(x*y).sum()))
    pd.DataFrame(corr,columns=["split","model","seed","horizon","phase","n",
                 "ss_obs","ss_pred","sp"]).to_csv(os.path.join(out,"pooled_centered_sums.csv"),index=False)

    # 2. event-level sums
    rows = []
    for phase in PHASES:
        sub = df if phase == "all" else df[df["phase"] == phase]
        g = sub.groupby(["split", "model", "seed", "event_id", "event_name", "year", "horizon"], sort=True)
        agg = g["signed_error"].agg(
            n="size",
            sum_err="sum",
            sse=lambda x: float(np.sum(np.square(x))),
            sae=lambda x: float(np.sum(np.abs(x))),
        ).reset_index()
        agg.insert(6, "phase", phase)
        rows.append(agg)
    sums = pd.concat(rows, ignore_index=True)
    sums.to_csv(os.path.join(out, "event_error_sums.csv"), index=False, float_format="%.9f")

    # 3. sanitised copies
    for name in ("metrics_summary.csv", "metrics_by_seed.csv", "per_event_metrics.csv",
                 "event_diff_dynamic_vs_identity.csv", "bootstrap_intervals.csv", "event_audit.csv"):
        shutil_copy_text(os.path.join(args.frozen_dir, name), os.path.join(out, name))
    with open(os.path.join(args.frozen_dir, "run_metadata.json"), encoding="utf-8") as f:
        meta = json.loads(sanitize_text(f.read()))
    with open(os.path.join(out, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out,"SuperMAG.txt"),"w",encoding="utf-8") as ack:
        ack.write(meta["supermag_acknowledgment_clean"]+"\n")
    for name in ("training_run.log","local_verify.log","training_verify.log","causal_audit.log"):
        path=os.path.join(args.frozen_dir,name)
        if os.path.isfile(path):
            shutil_copy_text(path,os.path.join(out,name))
    # training log table
    tl = pd.DataFrame([{k: v for k, v in t.items() if k != "val_mses"} for t in meta["training_log"]])
    tl.to_csv(os.path.join(out, "training_log.csv"), index=False)
    print(f"built release tables in {out}: {len(pts)} forecast changes, {len(sums)} event-sum rows")


def shutil_copy_text(src: str, dst: str) -> None:
    with open(src, encoding="utf-8", newline="") as f:
        txt = f.read()
    with open(dst, "w", encoding="utf-8", newline="") as f:
        f.write(sanitize_text(txt))


def _rmse(sse, n):
    return float(np.sqrt(sse / n))


def check(args) -> None:
    d = args.release_dir
    sums = pd.read_csv(os.path.join(d, "event_error_sums.csv"), keep_default_na=False)
    pts = pd.read_csv(os.path.join(d, "predictions_delta_all_seeds.csv"), keep_default_na=False)
    pe = pd.read_csv(os.path.join(d, "per_event_metrics.csv"), keep_default_na=False)
    mbs = pd.read_csv(os.path.join(d, "metrics_by_seed.csv"), keep_default_na=False)
    msum = pd.read_csv(os.path.join(d, "metrics_summary.csv"), keep_default_na=False)
    ed = pd.read_csv(os.path.join(d, "event_diff_dynamic_vs_identity.csv"), keep_default_na=False)
    bt = pd.read_csv(os.path.join(d, "bootstrap_intervals.csv"), keep_default_na=False)
    ea = pd.read_csv(os.path.join(d, "event_audit.csv"), keep_default_na=False)
    tol = 1e-6

    # (1) Common keys, support & pooled r. Also check delta-only publication.
    assert not {"y_pred","y_true","signed_error","anchor"} & set(pts)
    assert pts.loc[pts.model=="persistence","forecast_delta_nT"].eq(0).all()
    assert len(pts)==1104*17*3 and np.isfinite(pts.forecast_delta_nT).all()
    keys=["split","event_id","utc","phase","n_active_nodes","horizon"]
    assert not pts.duplicated(keys+["model","seed"]).any()
    assert pts.groupby(keys).size().eq(17).all()
    for phase in PHASES:
        part = pts if phase=="all" else pts[pts.phase==phase]
        k=["split","model","seed","event_id","horizon"]
        chk=part.groupby(k).size().rename("nc").reset_index()
        a=sums[sums.phase==phase].merge(chk,on=k,validate="one_to_one",how="outer")
        assert (a.n==a.nc).all()
    k=["split","model","seed","horizon","phase"]
    cs=pd.read_csv(os.path.join(d,"pooled_centered_sums.csv"))
    j=mbs.merge(cs,on=k,validate="one_to_one",how="outer")
    assert (j.n==j.n_samples).all()
    assert np.allclose(j.pearson_r,j.sp/np.sqrt(j.ss_obs*j.ss_pred),atol=1e-10,rtol=0)
    print("[1] 56304 forecasts, common keys and phase counts, pooled correlations from centered sums OK")

    # (2) per-event RMSE/MAE
    allp = sums[sums.phase == "all"]
    m = pe.merge(allp, on=["model", "seed", "split", "event_id", "horizon"], suffixes=("", "_s"))
    assert len(m) == len(pe)
    assert (m["n_samples"] == m["n"]).all()
    assert np.allclose(m["rmse"], np.sqrt(m["sse"] / m["n"]), atol=tol)
    assert np.allclose(m["mae"], m["sae"] / m["n"], atol=tol)
    print(f"[2] per-event RMSE/MAE recomputed from n/SSE/SAE ({len(m)} rows): OK")

    # (3) pooled by-seed metrics
    for phase in PHASES:
        s = sums[sums.phase == phase]
        pool = s.groupby(["model", "seed", "split", "horizon"]).agg(n=("n", "sum"), sse=("sse", "sum"), sae=("sae", "sum"), n_events=("event_id", "nunique")).reset_index()
        pool["rmse_r"] = np.sqrt(pool["sse"] / pool["n"])
        pool["mae_r"] = pool["sae"] / pool["n"]
        s2 = s.assign(erm=np.sqrt(s["sse"] / s["n"]))
        evm = s2.groupby(["model", "seed", "split", "horizon"])["erm"].mean().rename("event_rmse_mean_r").reset_index()
        pool = pool.merge(evm, on=["model", "seed", "split", "horizon"])
        ref = mbs[mbs.phase == phase]
        j = ref.merge(pool, on=["model", "seed", "split", "horizon"])
        assert len(j) == len(ref) == len(pool), f"(3) row mismatch phase={phase}"
        assert (j["n_samples"] == j["n"]).all() and (j["n_events_x"] == j["n_events_y"]).all()
        assert np.allclose(j["rmse"], j["rmse_r"], atol=tol) and np.allclose(j["mae"], j["mae_r"], atol=tol)
        assert np.allclose(j["event_rmse_mean"], j["event_rmse_mean_r"], atol=tol)
    print("[3] pooled RMSE/MAE and equal-weight event RMSE per seed/phase/split recomputed: OK")

    # (4) event differences (seed-averaged per-event RMSE) + paired-event bootstrap
    lookup = sums.assign(erm=np.sqrt(sums.sse/sums.n)).groupby(
        ["model","split","phase","horizon","event_id"]).erm.mean().to_dict()
    def ev_rmse(*key):
        return lookup.get(key, np.nan)

    nrow = 0
    for r in ed.itertuples():
        for col, (ma, mb) in {"diff_dyn_minus_id": ("gnn_dynamic", "gnn_identity"), "diff_dyn_minus_shuf": ("gnn_dynamic", "gnn_shuffled"),
                              "diff_dyn_minus_knn": ("gnn_dynamic", "gnn_magknn"), "diff_knn_minus_id": ("gnn_magknn", "gnn_identity")}.items():
            v = ev_rmse(ma, r.split, r.phase, r.horizon, r.event_id) - ev_rmse(mb, r.split, r.phase, r.horizon, r.event_id)
            assert abs(v - getattr(r, col)) < tol, (col, r)
        nrow += 1
    print(f"[4a] event-level RMSE differences recomputed ({nrow} rows): OK")

    nb = 0
    horizons = sorted(sums.horizon.unique().tolist())
    for ci, (cname, ma, mb) in enumerate(COMPARISONS):
        for split in ("val", "test"):
            ids = sorted(ea[ea.split == split]["event_id"].tolist())
            for phase in PHASES:
                for h in horizons:
                    diffs = []
                    for ev in ids:
                        ra, rb = ev_rmse(ma, split, phase, h, ev), ev_rmse(mb, split, phase, h, ev)
                        if np.isfinite(ra) and np.isfinite(rb):
                            diffs.append(ra - rb)
                    if not diffs:
                        continue
                    st = paired_event_bootstrap(np.array(diffs), n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED + ci * 100 + h)
                    ref = bt[(bt.comparison == cname) & (bt.split == split) & (bt.phase == phase) & (bt.horizon == h)]
                    assert len(ref) == 1
                    ref = ref.iloc[0]
                    for k in ("n_events", "n_improved", "equal_weight_mean_diff", "boot_ci_low_95", "boot_ci_high_95"):
                        assert abs(float(ref[k]) - float(st[k])) < tol, (cname, split, phase, h, k, ref[k], st[k])
                    nb += 1
    assert nb == len(bt), (nb, len(bt))
    print(f"[4b] paired-event bootstrap intervals recomputed from event sums ({nb} rows, seeds as in run): OK")

    # (5) summary across seeds
    s = mbs.groupby(["model", "split", "phase", "horizon"]).agg(r=("rmse", "mean"), mae=("mae", "mean"), pr=("pearson_r", "mean")).reset_index()
    j = msum.merge(s, on=["model", "split", "phase", "horizon"])
    assert len(j) == len(msum)
    assert np.allclose(j["rmse_mean"], j["r"], atol=tol) and np.allclose(j["mae_mean"], j["mae"], atol=tol)
    assert np.allclose(j["r_mean"],j["pr"],atol=tol)
    print("[5] metrics_summary seed means consistent with by-seed metrics: OK")

    # (6) completeness of test set
    t = sums[(sums.split == "test") & (sums.phase == "all")]
    assert t.event_id.nunique() == 11
    exp = {"persistence": 1, "global_ridge": 1, "global_mlp": 3, "gnn_identity": 3, "gnn_magknn": 3, "gnn_shuffled": 3, "gnn_dynamic": 3}
    for model, ns in exp.items():
        tm = t[t.model == model]
        assert tm.seed.nunique() == ns, (model, tm.seed.unique())
        assert tm.groupby(["seed", "horizon"]).event_id.nunique().eq(11).all()
        assert tm.groupby(["seed", "horizon"]).n.sum().eq(335).all()
    # identical sample counts per event across models
    cnt = t.groupby(["event_id", "horizon"])["n"].nunique()
    assert (cnt == 1).all()
    print("[6] test completeness: 11 events x 3 horizons x 7 models, seeds 3/3/3/3/3/1/1, 335 windows each: OK")
    print("\nRELEASE RECOMPUTE CHECK PASSED.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--frozen-dir", required=True)
    b.add_argument("--internal-predictions", required=True)
    b.add_argument("--out-dir", required=True)
    c = sub.add_parser("check")
    c.add_argument("--release-dir", required=True)
    args = ap.parse_args()
    build(args) if args.cmd == "build" else check(args)


if __name__ == "__main__":
    main()
