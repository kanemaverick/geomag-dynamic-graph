"""Export aggregate window counts and signed contributions. No model training."""
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile

import decompose as dec
import numpy as np

check = dec.check
HERE = Path(__file__).resolve().parent
EV = HERE.parents[1] if HERE.name == "code" else HERE.parents[1] / "evidence"
OUT = EV / "window"
NPZ = EV.parent / "study/data/hourly_qc.npz"
FROZEN = EV / "jumps"
PHYS = EV / "physics"
TOPOLOGY = PHYS / "hourly_topology_2020_2024.csv.gz"
FEATURES = PHYS / "forecast_features.csv.gz"
SOURCE = [TOPOLOGY, FEATURES, PHYS/"snapshot_summary.csv", PHYS/"manifest.json",
          FROZEN/"alerts.csv", FROZEN/"alert_summary.csv", FROZEN/"thresholds.csv",
          FROZEN/"risk_audit.csv", FROZEN/"manifest.json"]
BASE = datetime(2012, 1, 1, tzinfo=timezone.utc)
FIRST, STOP = 96432, 113976
SNAP = 108329
SPLIT = "test_2023_2024"
BATCH = 128
FLAGS = ("I_gt_O", "I_gt_half", "O_gt_half", "abs_R_gt_half")


def utc(t):
    return (BASE + timedelta(hours=int(t))).strftime("%Y-%m-%dT%H:00:00Z")


def stamp(t):
    return (BASE + timedelta(hours=int(t))).isoformat(sep=" ")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(262144), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def read_graph_reference():
    """Require agreement between the physics count table and causal density export."""
    density = np.empty(STOP-FIRST)
    pairs = np.empty((STOP-FIRST, 2), dtype=np.int64)
    dst = np.empty_like(density)
    for path in (TOPOLOGY, FEATURES):
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            read = csv.reader(f)
            header = next(read)
            ti, start, end, rho = [header.index(s) for s in
                                   ("t_idx", "time_start_utc", "time_end_utc", "raw_t70_edge_density")]
            if path == TOPOLOGY:
                p, e, obs = [header.index(s) for s in
                             ("raw_t70_n_possible_edges", "raw_t70_n_edges", "dst")]
            expected = FIRST
            for row in read:
                t = int(row[ti])
                if t < FIRST:
                    continue
                check(t == expected and row[start] == stamp(t) and row[end] == stamp(t+1),
                      f"reference time mismatch {t}")
                k = t-FIRST
                if path == TOPOLOGY:
                    den, num = float(row[p]), float(row[e])
                    check(den.is_integer() and num.is_integer() and 0 <= num <= den and den > 0,
                          f"invalid physics counts {t}")
                    pairs[k] = int(den), int(num)
                    density[k] = num/den
                    dst[k] = float(row[obs])
                check(float(row[rho]) == density[k], f"density mismatch at {t}")
                expected += 1
            check(expected == STOP, "incomplete reference grid")
    snapshot, = [r for r in rows(PHYS / "snapshot_summary.csv") if r["snapshot_id"] == "S2"]
    check(int(snapshot["t_idx"]) == SNAP and snapshot["time_end_utc"] == stamp(SNAP+1)
          and utc(SNAP+1) == "2024-05-10T18:00:00Z"
          and tuple(pairs[SNAP-FIRST]) == (int(snapshot["n_possible_edges"]), int(snapshot["n_edges_t70"]))
          and density[SNAP-FIRST] == float(snapshot["edge_density_t70"]), "snapshot mismatch")
    return pairs, density, dst


def frozen_alerts(dst, density):
    check(len(dst) == STOP-FIRST and np.isfinite(dst).all(), "invalid test Dst")
    quiet = np.convolve(dst > -50, np.ones(24, dtype=int), mode="valid") == 24
    eligible = np.flatnonzero(quiet[59-23:-3]) + 59 + FIRST
    risk, = [r for r in rows(FROZEN/"risk_audit.csv") if r["split"] == SPLIT]
    check(len(eligible) == int(risk["n_at_risk_hours"]) == 15070, "wrong eligibility count")
    frozen, = [r for r in rows(FROZEN/"thresholds.csv") if r["signal"] == "jump"]
    threshold = float(frozen["threshold"])
    baseline, = [r for r in rows(FROZEN/"alert_summary.csv")
                 if r["split"] == SPLIT and r["signal"] == "jump"]
    check(threshold == float(baseline["threshold"]), "threshold mismatch")
    triggers = set()
    issued = []
    for t in eligible.tolist():
        k = t-FIRST
        if density[k]-density[k-1] >= threshold:
            triggers.add(t)
            if not issued or t-issued[-1] >= 3:
                issued.append(t)
    alerts = [r for r in rows(FROZEN/"alerts.csv") if r["split"] == SPLIT and r["signal"] == "jump"]
    check(issued == [int(a["issue_t_idx"]) for a in alerts], "different issued alerts")
    check(len(triggers) == int(baseline["n_raw_triggers"]) == 143 and
          len(alerts) == int(baseline["n_alerts"]) == 128, "unexpected trigger or alert count")
    check(sum(a["outcome"] == "hit" for a in alerts) == int(baseline["hits"]) == 11 and
          sum(a["outcome"] == "false_alarm" for a in alerts) == int(baseline["false_alarms"]) == 117,
          "wrong outcome counts")
    for t, alert in zip(issued, alerts):
        k = t-FIRST
        check(alert["release_utc"] == utc(t+1) and
              float(alert["value"]) == density[k]-density[k-1], f"frozen jump mismatch {t}")
    return eligible.tolist(), triggers, dict(zip(issued, alerts)), threshold


def raw_blocks():
    """Stream B.npy sequentially. Hold one 128-hour block and 13 hours of H history."""
    with zipfile.ZipFile(NPZ) as z, z.open("B.npy") as f:
        check(np.lib.format.read_magic(f) == (1, 0), "unexpected NPY format")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        check(shape == (STOP, 68, 3) and not fortran and dtype == np.dtype("<f8"),
              "unexpected hourly archive layout")
        stride = shape[1]*shape[2]*dtype.itemsize
        left = FIRST*stride
        while left:
            data = f.read(min(262144, left))
            check(data, "truncated B data")
            left -= len(data)
        tail = np.empty((0, shape[1]))
        for start in range(FIRST, STOP, BATCH):
            end = min(start+BATCH, STOP)
            buf = f.read((end-start)*stride)
            b = np.frombuffer(buf, dtype=dtype).reshape(end-start, shape[1], 3)
            h = np.hypot(b[:, :, 0], b[:, :, 1])
            h[~np.isfinite(h)] = np.nan
            h = np.vstack((tail, h))
            yield start, end, start-len(tail)+1, np.diff(h, axis=0)
            tail = h[-13:].copy()
        check(not f.read(1), "unexpected data after test period")


def group_tables(series, labels, changes, drops):
    """The four groups overlap. Strict comparisons refer only to above-threshold rows."""
    names = ("eligible", "alerts", "hits", "false_alarms")
    outcomes = np.array(labels)
    hit = outcomes == "hit"
    false = outcomes == "false_alarm"
    masks = (np.ones(len(series), bool), hit | false, hit, false)
    stats, totals = [], []
    for name, use in zip(names, masks):
        x = series[use]
        for j, key in enumerate(("J", "I", "O", "R")):
            v = x[:, j]
            q1, median, q3 = np.quantile(v, [.25, .5, .75], method="linear")
            stats.append(dict(group=name, term=key, n=len(v), mean=v.mean(),
                              q25=q1, median=median, q75=q3))
        trigger = use & (outcomes != "below")
        nt = int(trigger.sum())
        totals.append(dict(group=name, n=int(use.sum()), triggers=nt,
                           alerts=int((use & (hit | false)).sum()), hits=int((use & hit).sum()),
                           false_alarms=int((use & false).sum()), changed_support=int(changes[use].sum()),
                           frames_with_drops=int((drops[use] > 0).sum()), dropped_pairs=int(drops[use].sum()),
                           **{key: int(series[trigger, j+4].sum()) for j, key in enumerate(FLAGS)},
                           I_gt_half_fraction=float(series[trigger, 5].sum()/nt)))
    return stats, totals


def write_table(name, records):
    with (OUT/name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def export(pairs, density, eligible, triggers, alerts, threshold):
    series = np.empty((len(eligible), 8))
    changes = np.zeros(len(eligible), dtype=bool)
    drops = np.zeros(len(eligible), dtype=int)
    labels, detail = [], []
    max_error = 0.
    last, new_graph, cursor = None, None, 0
    with gzip.GzipFile(OUT/"eligible.csv.gz", "wb", compresslevel=5, mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
        for start, end, offset, dh in raw_blocks():
            while cursor < len(eligible) and eligible[cursor] < end:
                t = eligible[cursor]
                i, k = t-offset, t-FIRST
                check(start <= t and i >= 12, "bad chunk boundary")
                block = dh[i-12:i+1]
                raw = t in triggers
                views = dec.four_graphs(block, new_graph if t-1 == last else None, audit=raw)
                new_graph, last = views[1], t
                counts = dec.counts(views)
                check((counts["p_old"], counts["e_old"]) == tuple(pairs[k-1]) and
                      (counts["p_new"], counts["e_new"]) == tuple(pairs[k]),
                      f"original graph counts differ at {t}")
                m = dec.terms(counts)
                check(m["J"] == density[k]-density[k-1] and raw == (m["J"] >= threshold),
                      f"jump or trigger differs at {t}")
                max_error = max(max_error, abs(m["J"]-m["I"]-m["O"]-m["R"]))
                changes[cursor] = counts["p_intersection"] < max(counts["p_old"], counts["p_new"])
                drops[cursor] = counts["p_intersection"]-counts["p_shared"]
                alert = alerts.get(t)
                status = alert["outcome"] if alert else ("cooldown" if raw else "below")
                labels.append(status)
                series[cursor] = [m[key] for key in ("J", "I", "O", "R", *FLAGS)]
                base = dict(issue_t_idx=t, time_start_utc=utc(t), release_utc=utc(t+1),
                            status=status, **counts)
                compact = dict(**base, **{key: m[key] for key in ("J", "I", "O", "R")})
                if cursor == 0:
                    writer = csv.DictWriter(f, fieldnames=list(compact), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(compact)
                if alert:
                    check(m["J"] == float(alert["value"]), f"inexact alert {t}")
                    detail.append(dict(**base, old_sample_t_idx=t-12, old_sample_end_utc=utc(t-11),
                                       is_snapshot=int(t == SNAP), event_t_idx=alert["event_t_idx"],
                                       lead_end_h=alert["lead_end_h"], lead_start_h=alert["lead_start_h"],
                                       **m))
                cursor += 1
    check(cursor == len(eligible) and len(detail) == 128, "incomplete export")
    snapshot, = [r for r in detail if r["is_snapshot"]]
    check(snapshot["status"] == "hit", "snapshot overlap")
    stats, counts = group_tables(series, labels, changes, drops)
    write_table("alerts.csv", detail)
    write_table("snapshot.csv", [snapshot])
    write_table("summary.csv", stats)
    write_table("counts.csv", counts)
    print("PASS 15070 original old/new denominators, edge counts, densities and jumps")
    print("PASS 143 triggers x 4 pair/edge masks independently centered, 128 alerts identical")
    print("PASS integer identity 15070/15070, max floating absolute error", max_error)
    print("All alerts:", counts[1])
    print("S2:", {k: snapshot[k] for k in ("release_utc", "J", "I", "O", "R")})


def main():
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "single thread, batch hours", BATCH)
    hashes = {str(p.relative_to(EV)): sha(p) for p in SOURCE}
    archive_hash = sha(NPZ)
    check(json.loads((PHYS/"manifest.json").read_text())["dataset"]["sha256"] == archive_hash,
          "archive hash differs from physics")
    frozen = json.loads((FROZEN/"manifest.json").read_text())
    for key in ("alerts.csv", "thresholds.csv", "alert_summary.csv", "risk_audit.csv"):
        check(hashes["jumps/"+key] == frozen["csv_sha256"][key], f"frozen table changed {key}")
    check(hashes["physics/"+FEATURES.name] == frozen["physics_sha256"][FEATURES.name],
          "causal features changed")
    pairs, density, physics_dst = read_graph_reference()
    with np.load(NPZ, allow_pickle=False) as z:
        time, dst = z["time"], z["dst"][FIRST:]
    check(np.array_equal(time, np.arange("2012-01-01T00", "2025-01-01T00", dtype="datetime64[h]")),
          "unexpected time grid")
    check(np.array_equal(dst, physics_dst), "physics Dst mismatch")
    print("PASS archive and frozen inputs checked, exact physics/forecast density agreement")
    eligible, triggers, alerts, threshold = frozen_alerts(dst, density)
    (OUT/"code").mkdir(exist_ok=True, parents=True)
    export(pairs, density, eligible, triggers, alerts, threshold)
    names = ("eligible.csv.gz", "alerts.csv", "snapshot.csv", "summary.csv", "counts.csv")
    manifest = dict(python=sys.version.split()[0], numpy=np.__version__, threshold=threshold,
                    hourly_qc_sha256=archive_hash, evidence_sha256=hashes,
                    output_sha256={name: sha(OUT/name) for name in names})
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    if HERE != OUT/"code":
        for name in ("decompose.py", "run.py", "verify.py", "test_window.py"):
            shutil.copyfile(HERE/name, OUT/"code"/name)
        shutil.copyfile(HERE/"README.md", OUT/"README.md")


if __name__ == "__main__":
    main()
