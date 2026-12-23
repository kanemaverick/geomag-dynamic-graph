"""Run from study/jumps or evidence/jumps/code. --verify never opens the NPZ or writes output."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import sys

import detector as d
import numpy as np

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1] if HERE.name == "code" else HERE.parents[1] / "evidence"
ROOT = EVIDENCE.parent
OUT = EVIDENCE / "jumps"
PHYSICS = EVIDENCE / "physics"
FEATURES = "forecast_features.csv.gz"
CONTROLS = dict(quiet="controls_dst50_nonoverlap.csv",
                at_risk="controls_at_risk_dst50_nonoverlap.csv")
FIELD_NAMES = ("raw_t70_edge_density", "cmrcos_t70_edge_density", "raw_dh_rms_median")
EPOCH = datetime(2012, 1, 1, tzinfo=timezone.utc)
GRID = np.arange("2012-01-01T00", "2025-01-01T00", dtype="datetime64[h]")
VAL = int(GRID.searchsorted(np.datetime64("2022-01-01T00")))
TEST = int(GRID.searchsorted(np.datetime64("2023-01-01T00")))
SPLITS = {"val_2022": (VAL, TEST), "test_2023_2024": (TEST, len(GRID))}


def utc(i):
    return (EPOCH + timedelta(hours=int(i))).strftime("%Y-%m-%dT%H:00:00Z")


def physics_time(i):
    return (EPOCH + timedelta(hours=int(i))).isoformat(sep=" ")


def load_features():
    result = np.empty((len(GRID), len(FIELD_NAMES)))
    with gzip.open(PHYSICS / FEATURES, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        d.require(header[:3] == ["t_idx", "time_start_utc", "time_end_utc"], "bad grid header")
        fields = [header.index(key) for key in FIELD_NAMES]
        start = physics_time(0)
        count = 0
        for i, row in enumerate(reader):
            end = physics_time(i+1)
            d.require(row[:3] == [str(i), start, end], f"feature grid mismatch at {i}")
            result[i] = [float(row[j]) if row[j] else np.nan for j in fields]
            start, count = end, i+1
        d.require(count == len(GRID), "incomplete feature grid")
    return result


def raw_observations():
    # Only these two arrays are materialised. No station data or raw archive hash needed.
    with np.load(ROOT / "study/data/hourly_qc.npz", allow_pickle=False) as archive:
        time, dst = archive["time"], archive["dst"]
    d.require(np.array_equal(time, GRID) and dst.shape == GRID.shape, "bad hourly grid")
    d.require(np.isfinite(dst).all(), "unexpected Dst gap in fixed archive")
    # Check event definitions at split boundaries on the full axis as well.
    full_events = d.crossings(dst)
    for lo, hi in SPLITS.values():
        local = d.crossings(dst[lo:hi]) + lo
        d.require(np.array_equal(local, full_events[(full_events >= lo) & (full_events < hi)]),
                  "split boundary changes event catalog")
    hashes = {"time_hours_since_1970_le_i8": sha(time.astype("<i8").tobytes()),
              "dst_le_f8": sha(dst.astype("<f8").tobytes())}
    return d.eligible(dst[:VAL]), dst[VAL:], hashes


def runs(mask):
    edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0)).reshape(-1, 2)
    return [dict(first_t_idx=a, stop_exclusive_t_idx=b, hours=b-a) for a, b in edges]


def delivered_observations():
    # Refit from the delivered training eligibility mask. Read only grid and observed
    # Dst for 2022-24, without using model probabilities, eligibility or future labels.
    mask = np.zeros(VAL, dtype=bool)
    with (OUT / "train_eligible_runs.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a, b = int(row["first_t_idx"]), int(row["stop_exclusive_t_idx"])
            d.require(d.HEAD <= a < b <= VAL-d.HORIZON, "bad training run")
            mask[a:b] = True
    values = np.empty(len(GRID) - VAL)
    for split, (lo, hi) in SPLITS.items():
        with gzip.open(EVIDENCE / "risk" / f"predictions_{split}.csv.gz", "rt") as f:
            rows = csv.reader(f)
            header = next(rows)
            cols = [header.index(k) for k in ("t_idx", "time_start_utc", "time_end_utc", "dst_t")]
            i = lo
            for row in rows:
                idx, start, end, value = (row[j] for j in cols)
                d.require(i < hi and (idx, start, end) == (str(i), utc(i), utc(i+1)),
                          f"observation grid mismatch at {i}")
                values[i-VAL] = float(value)
                i += 1
            d.require(i == hi, "incomplete observation grid")
    return mask, values


def read_controls(events, dst):
    kept = []
    for e in events:
        if not kept or e >= kept[-1] + 48:
            kept.append(e)
    d.require(len(kept) == 49, "unexpected non-overlap count")
    pairs = {}
    for key, file in CONTROLS.items():
        group = {}
        with (PHYSICS / file).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                e, c = int(row["event_t_idx"]), int(row["control_t_idx"])
                d.require(row["matched"] == "True" and e in kept and e not in group
                          and int(row["event_id"]) == events.index(e)+1, f"bad {key} event {e}")
                d.require(TEST+24 <= c < len(GRID)-12 and c not in group.values()
                          and np.all(dst[c-TEST-24:c-TEST+13] > d.DST_LIMIT),
                          f"invalid {key} control {c}")
                d.require((row["event_time_start_utc"], row["control_time_start_utc"],
                           row["control_time_end_utc"]) ==
                          (physics_time(e), physics_time(c), physics_time(c+1)),
                          f"{key} timestamps mismatch")
                group[e] = c
        d.require(sorted(group) == kept, f"mismatched {key} pairs")
        pairs[key] = group
    return kept, pairs


def timing(group, peaks):
    return dict(group=group, n=len(peaks), **{
        f"n_m{k}": sum(p["peak_lag_h"] == -k for p in peaks) for k in (3, 2, 1)
    })


def compare_peaks(tables, events, dst, jump):
    kept, pairs = read_controls(events, dst)
    peaks = {"paired_events": [d.peak(jump, e-TEST) for e in kept]}
    for key, group in pairs.items():
        peaks[key] = [d.peak(jump, group[e]-TEST) for e in kept]
    for key, values in peaks.items():
        tables["peak_timing"].append(timing(key, values))
    differences = np.empty((len(kept), len(pairs)))
    for i, e in enumerate(kept):
        p = peaks["paired_events"][i]
        row = dict(event_id=events.index(e)+1, event_t_idx=e, event_start_utc=utc(e), **p)
        for j, (key, group) in enumerate(pairs.items()):
            c, q = group[e], peaks[key][i]
            differences[i, j] = p["peak"] - q["peak"]
            fields = dict(t_idx=c, start_utc=utc(c), **q, event_minus_control=differences[i, j])
            row.update({f"{key}_{field}": value for field, value in fields.items()})
        tables["pair_peaks"].append(row)
    low, high = d.paired_ci(differences)
    for j, key in enumerate(pairs):
        tables["paired_ci"].append(dict(
            control=key, n_pairs=len(kept),
            mean_event_peak=np.mean([p["peak"] for p in peaks["paired_events"]]),
            mean_control_peak=np.mean([p["peak"] for p in peaks[key]]),
            mean_paired_difference=differences[:, j].mean(), ci95_low=low[j], ci95_high=high[j],
            resamples=d.N_RESAMPLES, seed=d.SEED))


def evaluate(tables, split, dst, x, thresholds):
    lo, hi = SPLITS[split]
    mask = d.eligible(dst)
    # Issue on backward features and current/history Dst alone.
    decisions = {key: d.issue(signal, mask, thresholds[key]) for key, signal in x.items()}
    events = d.crossings(dst).tolist()
    d.require(all(e >= 3 for e in events), "insufficient prehistory")
    risk36 = d.eligible(dst, head=36)
    d.require(np.array_equal(np.flatnonzero(risk36 ^ mask), np.arange(36, 59)),
              "risk protocol difference not confined to head hours 36..58")
    windows = np.array([mask[e-3:e] for e in events])
    n_risk, n_evt, n_pos = int(mask.sum()), len(events), int(windows.sum())
    expected = (15070, 50, 149) if lo == TEST else (7976, 21, 63)
    d.require((n_risk, n_evt, n_pos) == expected, f"risk/event discrepancy in {split}")
    tables["risk_audit"].append(dict(
        split=split, grid_hours=len(dst), first_issue_t_idx=lo+d.HEAD,
        last_issue_t_idx=hi-d.HORIZON-1, candidate_hours=len(dst)-d.HEAD-d.HORIZON,
        n_at_risk_hours=n_risk, risk_head36_hours=int(risk36.sum()),
        hours_le_m50=int((dst <= d.DST_LIMIT).sum()), n_events=n_evt,
        eligible_pre3_windows=n_pos, events_all_three_eligible=int(windows.all(axis=1).sum())))
    event_rows = {}
    for k, e in enumerate(events):
        row = dict(split=split, event_id=k+1, event_t_idx=e+lo, event_start_utc=utc(e+lo),
                   event_end_utc=utc(e+lo+1), eligible_m3=int(mask[e-3]),
                   eligible_m2=int(mask[e-2]), eligible_m1=int(mask[e-1]),
                   **d.peak(x["jump"], e))
        row["peak_eligible"] = int(mask[e+row["peak_lag_h"]])
        event_rows[e] = row
    tables["peak_timing"].append(timing(split, list(event_rows.values())))
    for key, (triggers, alerts) in decisions.items():
        hits, metrics = d.score(alerts, events)
        tables["alert_summary"].append(dict(
            split=split, signal=key, threshold=thresholds[key], n_at_risk_hours=n_risk,
            n_raw_triggers=triggers, **metrics))
        for i in alerts:
            e = hits.get(i)
            tables["alerts"].append(dict(
                split=split, signal=key, issue_t_idx=i+lo, release_utc=utc(i+lo+1),
                value=x[key][i], outcome="hit" if e is not None else "false_alarm",
                event_t_idx=e+lo if e is not None else None,
                event_start_utc=utc(e+lo) if e is not None else None,
                event_end_utc=utc(e+lo+1) if e is not None else None,
                lead_end_h=e-i if e is not None else None, lead_start_h=e-i-1 if e is not None else None))
        issued = {e: i for i, e in hits.items()}
        for e, row in event_rows.items():
            hit = e in issued
            row[f"{key}_outcome"] = "hit" if hit else "miss"
            row[f"{key}_release_utc"] = utc(issued[e]+lo+1) if hit else None
            row[f"{key}_lead_end_h"] = e-issued[e] if hit else None
            row[f"{key}_lead_start_h"] = e-issued[e]-1 if hit else None
    tables["events"].extend(event_rows.values())
    if lo == TEST:
        compare_peaks(tables, [e+lo for e in events], dst, x["jump"])


def compute(features, mask, observations):
    d.require(len(mask) == VAL and mask.sum() == 80430, "unexpected training cohort")
    train = d.signals(features[:VAL])
    thresholds = d.freeze(train, mask)
    tables = {name: [] for name in ("risk_audit", "alert_summary", "alerts", "events",
                                    "peak_timing", "pair_peaks", "paired_ci")}
    tables["train_eligible_runs"] = runs(mask)
    tables["thresholds"] = [
        dict(signal=key, train_hours=int(mask.sum()), q=0.99, method="linear", threshold=value,
             train_ge_count=int(np.count_nonzero(train[key][mask] >= value)))
        for key, value in thresholds.items()]
    for split, (lo, hi) in SPLITS.items():
        evaluate(tables, split, observations[lo-VAL:hi-VAL], d.signals(features[lo:hi]), thresholds)
    return tables


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def encode(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="read-only replay on delivered data")
    args = parser.parse_args()
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "single process, 1 BLAS thread")
    if args.verify:
        print("Read-only replay from training runs and observed dst_t in evidence/risk")
        train_mask, obs = delivered_observations()
    else:
        print("Full calculation from study/data/hourly_qc.npz [time, dst]")
        train_mask, obs, raw_hashes = raw_observations()
    features = load_features()
    tables = compute(features, train_mask, obs)
    records = {f"{name}.csv": encode(rows) for name, rows in tables.items()}
    audit = {"physics_sha256": {name: file_sha(PHYSICS / name)
                                for name in [FEATURES, *CONTROLS.values()]},
             "val_test_dst_le_f8_sha256": sha(obs.astype("<f8").tobytes()),
             "train_mask_u1_sha256": sha(train_mask.astype("u1").tobytes()),
             "csv_sha256": {name: sha(data) for name, data in records.items()}}
    for name in ("risk_audit", "alert_summary", "peak_timing", "paired_ci"):
        print(records[name+".csv"].decode(), end="")
    if args.verify:
        stored = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        for key, item in audit.items():
            d.require(item == stored[key], f"manifest mismatch: {key}")
        for name, data in records.items():
            d.require(data == (OUT / name).read_bytes(), f"CSV mismatch: {name}")
        print(f"PASS: {len(records)} tables byte-identical, inputs and derived mask verified")
    else:
        (OUT / "code").mkdir(exist_ok=True, parents=True)
        for name, data in records.items():
            (OUT / name).write_bytes(data)
        if HERE != OUT / "code":
            shutil.copyfile(HERE / "README.md", OUT / "README.md")
            for name in ("run.py", "detector.py", "test_detector.py"):
                shutil.copyfile(HERE / name, OUT / "code" / name)
        audit.update(npz_array_sha256=raw_hashes, numpy=np.__version__, python=sys.version.split()[0])
        (OUT / "manifest.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
        print(f"PASS: wrote {len(records)} tables, manifest, and code to evidence/jumps")


if __name__ == "__main__":
    main()
