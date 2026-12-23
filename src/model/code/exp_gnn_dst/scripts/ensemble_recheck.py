"""Recompute frozen ensembles and align May curves using only predictions_test.csv.gz."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = [42, 123, 456]
HS = [1, 2, 3]
HOUR = pd.Timedelta(hours=1)


def read_rows(src):
    rows = pd.read_csv(src, dtype={"model": "category"})
    obs = ["obs_t", "obs_h1", "obs_h2", "obs_h3"]
    pred = ["pred_h1", "pred_h2", "pred_h3"]
    assert np.isfinite(rows[obs + pred].to_numpy()).all()
    rows["time_utc"] = pd.to_datetime(rows.time_utc, utc=True)
    assert sorted(rows.seed.unique()) == SEEDS and rows.model.nunique() == 9
    groups = rows.groupby(["model", "seed"], observed=True, sort=False)
    assert groups.ngroups == 27
    expected = pd.date_range("2023-01-03 11:00", "2024-12-31 20:00", freq="h", tz="UTC")
    per_seed, ref = {}, None
    for (model, seed), g in groups:
        g = g.set_index("time_utc").sort_index()
        assert g.index.equals(expected), (model, seed)
        if ref is None:
            ref = g[obs].to_numpy()
        np.testing.assert_array_equal(ref, g[obs].to_numpy())
        per_seed.setdefault(model, {})[int(seed)] = g[pred].to_numpy()
    for h in HS:
        np.testing.assert_array_equal(ref[h:, 0], ref[:-h, h])
    return expected, ref, per_seed


def summarize(src, out):
    t, obs, seeds = read_rows(src)
    y = obs[:, 1:]
    ens = {m: np.mean([p[s] for s in SEEDS], axis=0) for m, p in seeds.items()}
    np.testing.assert_array_equal(ens["persistence"], obs[:, [0, 0, 0]])
    base = np.mean((y - obs[:, :1]) ** 2, axis=0)
    may = pd.date_range("2024-05-01", periods=31*24, freq="h", tz="UTC")
    curve = pd.DataFrame({"target_start_utc": may, "valid_end_utc": may + HOUR})
    curve["obs_nT"] = obs[t.get_indexer(may), 0]
    for h in HS:
        curve[f"issue_end_h{h}_utc"] = may + (1-h)*HOUR
    measures, troughs = [], []
    for model, yp in ens.items():
        mse = np.mean((yp - y)**2, axis=0)
        a = np.column_stack([np.sqrt(mse), np.mean(abs(yp-y), axis=0),
                             [np.corrcoef(x, z)[0, 1] for x, z in zip(yp.T, y.T)],
                             1 - mse/base, 1 - np.sqrt(mse/base)])
        for key, vals in zip(["h1", "h2", "h3", "mean3"], [*a, a.mean(axis=0)]):
            measures.append([model, key, len(y), *vals])
        for j, h in enumerate(HS):
            ix = t.get_indexer(may - h*HOUR)
            assert (ix >= 0).all()
            np.testing.assert_array_equal(y[ix, j], curve.obs_nT)
            p = yp[ix, j]
            curve[f"{model}_h{h}_nT"] = p
            k, i = int(curve.obs_nT.argmin()), int(p.argmin())
            lo = curve.obs_nT.iloc[k]
            troughs.append([model, h, lo, may[k], may[k]+HOUR, p[i], may[i], may[i]+HOUR,
                            i-k, p[i]-lo, p[k], p[k]-lo, may[k]+(1-h)*HOUR])
    metrics = pd.DataFrame(measures, columns=["model","horizon","n","rmse_nT","mae_nT","r",
                                              "skill_mse","skill_rmse"])
    valleys = pd.DataFrame(troughs, columns=["model","h","obs_min_nT","obs_start_utc","obs_end_utc",
        "pred_min_nT","pred_start_utc","pred_end_utc","lag_h","min_error_nT","pred_at_obs_min_nT",
        "error_at_obs_min_nT","issue_end_at_obs_min_utc"])
    out.mkdir(parents=True, exist_ok=True)
    for name, f in [("ensemble_metrics", metrics), ("may2024_ensemble_minima", valleys),
                    ("may2024_aligned_curves", curve)]:
        f.to_csv(out / (name + ".csv"), index=False, date_format="%Y-%m-%dT%H:%M:%SZ", float_format="%.10g")
    print(f"Aligned {len(t)} timestamps x 9 models x 3 seeds. Forecasts and observations finite.")
    print(metrics[metrics.horizon.eq("mean3")].to_string(index=False))
    print(valleys[valleys.model.eq("gnn_dynamic_obs")].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    summarize(args.predictions, args.out)
