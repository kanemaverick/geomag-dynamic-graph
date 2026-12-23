"""Read-only reanalysis from endpoint counts. No station observations needed."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent if HERE.name == "code" else HERE.parents[1]/"evidence/phase"
BASE = datetime(2012, 1, 1)
GROUPS = ("event", "quiet", "at_risk")
EFFECTS = (*GROUPS, "event_minus_quiet", "event_minus_at_risk")
WINDOWS = {"far": tuple(range(-24, -14)), "near": (-3, -2, -1)}
METRICS = ("D0", "E", "D0_minus_E", "D10")
SHIFTS = tuple(f"edges_shift_{k:02}" for k in range(12))
SEED, REPS = 20261223, 10000


def check(ok, label):
    if not ok:
        raise ValueError(label)


def utc(t):
    return (BASE+timedelta(hours=int(t))).strftime("%Y-%m-%dT%H:00:00Z")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(262144), b""):
            digest.update(buf)
    return digest.hexdigest()


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def encode(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("utf-8")


def from_counts(row):
    n10, p10, e10, n, pairs = [int(row[k]) for k in
                               ("n_active10", "pairs10", "edges10", "n_complete", "pairs")]
    edges = [int(row[k]) for k in SHIFTS]
    check(2 <= n <= n10 <= 68 and pairs == n*(n-1)//2 and
          0 < pairs <= p10 <= n10*(n10-1)//2, "inconsistent denominator")
    check(all(0 <= k <= pairs for k in edges) and
          0 <= e10-edges[0] <= p10-pairs and sum(edges) == int(row["total_shift_edges"]),
          "inconsistent phase counts")
    d0 = edges[0]/pairs
    expected = sum(edges)/(12*pairs)
    excess = (12*edges[0]-sum(edges))/(12*pairs)
    check(abs(d0-expected-excess) < 1e-15 and
          abs(expected-sum(v/pairs for v in edges)/12) < 1e-15, "phase arithmetic")
    return d0, expected, excess, e10/p10


def joint_bootstrap(changes):
    """Sample one row per event, preserving all groups, metrics and pairings."""
    rng = np.random.default_rng(SEED)
    samples = np.empty((REPS, *changes.shape[1:]))
    for a in range(0, REPS, 200):
        ids = rng.integers(0, 49, size=(200,49))
        samples[a:a+200] = changes[ids].mean(axis=1)
    check(np.max(np.abs(samples[:,:,0]-samples[:,:,1]-samples[:,:,2])) < 1e-14,
          "resampled terms do not add")
    return np.quantile(samples, [.025, .975], axis=0, method="linear")


def tables(records):
    # Input order immaterial. All joins use the frozen ID, anchor, group and lag.
    lookup, event_by_id, anchor_by_group = {}, {}, {}
    unique_times = set()
    for row in records:
        eid, event, anchor, lag, t = [int(row[k]) for k in
            ("event_id", "event_t_idx", "anchor_t_idx", "lag_h", "t_idx")]
        group = row["group"]
        key = eid, group, lag
        check(group in GROUPS and key not in lookup and lag in WINDOWS[row["window"]] and
              t == anchor+lag and t not in unique_times, "endpoint alignment")
        check(row["time_start_utc"] == utc(t) and row["time_end_utc"] == utc(t+1)
              and row["anchor_start_utc"] == utc(anchor) and row["event_start_utc"] == utc(event),
              "timestamp mismatch")
        check(event_by_id.setdefault(eid,event) == event and
              anchor_by_group.setdefault((eid,group), anchor) == anchor and
              ((group == "event") == (event == anchor)), "event matching")
        vals = from_counts(row)
        check(all(abs(float(row[k])-x) < 1e-15 for k,x in zip(METRICS, vals)), "stored densities")
        lookup[key] = vals
        unique_times.add(t)
    ids = sorted(event_by_id)
    check(len(ids) == 49 and len(lookup) == 49*3*13 and
          np.all(np.diff([event_by_id[i] for i in ids]) >= 48), "cohort or table length")
    # Equal endpoint weights within each event-window, then equal event weights.
    base = np.empty((49, 3, 2, 4))
    by_group = []
    for i, eid in enumerate(ids):
        for j, group in enumerate(GROUPS):
            anchor = anchor_by_group[eid, group]
            row = dict(event_id=eid, event_t_idx=event_by_id[eid], group=group,
                       anchor_t_idx=anchor, anchor_start_utc=utc(anchor))
            for k, (window, lags) in enumerate(WINDOWS.items()):
                base[i,j,k] = np.mean([lookup[eid,group,lag] for lag in lags], axis=0)
            for m, metric in enumerate(METRICS):
                far, near = base[i,j,:,m]
                row.update({metric+"_far":far, metric+"_near":near, metric+"_change":near-far})
            by_group.append(row)
    stacked = np.concatenate((base, base[:,0:1]-base[:,1:3]),axis=1)
    changes = stacked[:,:,1]-stacked[:,:,0]
    check(np.max(np.abs(changes[:,:,0]-changes[:,:,1]-changes[:,:,2])) < 1e-14, "event additivity")
    check(np.max(np.abs(changes[:,3:]-(changes[:,0:1]-changes[:,1:3]))) < 1e-14, "paired alignment")
    paired = []
    for i,eid in enumerate(ids):
        row = dict(event_id=eid, event_t_idx=event_by_id[eid],
                   quiet_t_idx=anchor_by_group[eid,"quiet"], at_risk_t_idx=anchor_by_group[eid,"at_risk"])
        for j, effect in enumerate(EFFECTS):
            for m, metric in enumerate(METRICS):
                row[effect+"_"+metric] = changes[i,j,m]
        paired.append(row)
    low, high = joint_bootstrap(changes[:,:,:3])
    summary, restriction = [], []
    for j,effect in enumerate(EFFECTS):
        far, near = stacked[:,j].mean(axis=0)
        change = changes[:,j].mean(axis=0)
        for m,metric in enumerate(METRICS[:3]):
            summary.append(dict(effect=effect, metric=metric, n_events=49, far=far[m], near=near[m],
                                change=change[m], ci95_low=low[j,m], ci95_high=high[j,m]))
        restriction.append(dict(effect=effect, D10_far=far[3], D10_near=near[3], D10_change=change[3],
                                D0_far=far[0], D0_near=near[0], D0_change=change[0],
                                restriction_change=change[0]-change[3]))
    coverage = []
    for group in GROUPS:
        for win in WINDOWS:
            rows = [r for r in records if r["group"] == group and r["window"] == win]
            stats = dict(group=group, window=win, n_windows=len(rows),
                         n_restricted=sum(int(r["pairs"]) < int(r["pairs10"]) for r in rows))
            for field in ("n_active10","n_complete","pairs10","pairs"):
                vals = [int(r[field]) for r in rows]
                stats.update({field+"_min":min(vals),field+"_mean":np.mean(vals),field+"_max":max(vals)})
            stats["pairs_removed"] = sum(int(r["pairs10"])-int(r["pairs"]) for r in rows)
            stats["edges_removed"] = sum(int(r["edges10"])-int(r[SHIFTS[0]]) for r in rows)
            coverage.append(stats)
    return dict(event_values=by_group, paired_changes=paired, summary=summary,
                restriction=restriction, coverage=coverage)


def main():
    manifest = json.loads((OUT/"manifest.json").read_text(encoding="utf-8"))
    for name,digest in manifest["output_sha256"].items():
        check(digest == sha(OUT/name), "hash mismatch "+name)
    result = tables(read(OUT/"raw_counts.csv"))
    for name, rows in result.items():
        original = read(OUT/(name+".csv"))
        check(len(original) == len(rows), "row count "+name)
        for a,b in zip(original, rows):
            check(a.keys() == b.keys() and all(a[k] == v if isinstance(v,str)
                  else abs(float(a[k])-v)<2e-14 for k,v in b.items()), "replay mismatch "+name)
    print("PASS 1911 counted endpoints, 147 group records, 49 paired events, 10000 joint bootstrap draws")
    print("PASS 5 reconstructed tables and original count file sha256, tolerance 2e-14")
    print("Primary",encode([result["summary"][-1]]).decode().strip())


if __name__ == "__main__":
    main()
