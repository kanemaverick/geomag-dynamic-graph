"""Read-only verification using only aggregate counts. Default mode needs the standard library."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
from fractions import Fraction
import gzip
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
from statistics import quantiles

HERE = Path(__file__).resolve().parent
OUT = HERE.parent if HERE.name == "code" else HERE.parents[1]/"evidence/window"
TERMS = ("J", "I", "O", "R")
FLAGS = ("I_gt_O", "I_gt_half", "O_gt_half", "abs_R_gt_half")
GROUPS = ("eligible", "alerts", "hits", "false_alarms")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return isclose(float(a), float(b), rel_tol=0, abs_tol=2e-15)


def utc(index):
    return (datetime(2012, 1, 1) + timedelta(hours=index)).isoformat()+"Z"


def read(name):
    with (OUT/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def reference(manifest):
    import run
    for name, expected in manifest["evidence_sha256"].items():
        check(run.sha(run.EV/name) == expected, "source changed: "+name)
    pairs, density, dst = run.read_graph_reference()
    hours, triggers, alerts, cutoff = run.frozen_alerts(dst, density)
    check(cutoff == manifest["threshold"], "threshold changed")
    return pairs, hours, triggers, alerts


def exact(row):
    t = int(row["issue_t_idx"])
    pu, pv, a, b, n, dc, dw, m = (int(row[k]) for k in
        ("p_old", "p_new", "e_old", "e_new", "p_intersection", "drop_core", "drop_union", "p_shared"))
    check(0 < m <= n <= min(pu, pv) and 0 <= max(dc, dw) <= n-m <= dc+dw,
          f"invalid support {t}")
    eu, ev, ec, ew = (int(row["e_"+key]) for key in ("u", "v", "0", "uv"))
    check(all(0 <= x <= m for x in (eu, ev, ec, ew)) and
          0 <= a-eu <= pu-m and 0 <= b-ev <= pv-m, f"invalid edge counts {t}")
    u, v, c, w = (Fraction(x, m) for x in (eu, ev, ec, ew))
    old, new = Fraction(a, pu), Fraction(b, pv)
    j = new-old
    i = ((v-c)+(w-u))/2
    o = ((c-u)+(v-w))/2
    r = (new-v)-(old-u)
    check(j == i+o+r, f"inexact identity {t}")
    check(float(row["J"]) == float(new)-float(old), f"density difference {t}")
    check(all(close(row[key], term) for key, term in zip(TERMS, (j, i, o, r))), f"terms {t}")
    values = dict(rho_old=old, rho_new=new, d_u=u, d_v=v, d_0=c, d_uv=w)
    flags = dict(zip(FLAGS, (i > o, i > j/2, o > j/2, abs(r) > j/2)))
    return values, flags, n < max(pu, pv), n-m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true",
                        help="also check frozen physics and jumps files with NumPy, no NPZ")
    args = parser.parse_args()
    manifest = json.loads((OUT/"manifest.json").read_text())
    for name, expected in manifest["output_sha256"].items():
        check(hashlib.sha256((OUT/name).read_bytes()).hexdigest() == expected, f"file changed {name}")
    if args.reference:
        pairs, hours, triggers, frozen = reference(manifest)
    alerts = read("alerts.csv")
    snap, = read("snapshot.csv")
    check(len(alerts) == 128 and [r for r in alerts if r["is_snapshot"] == "1"] == [snap]
          and snap["release_utc"] == "2024-05-10T18:00:00Z", "snapshot overlap")
    stats = {g: {k: [] for k in TERMS} for g in GROUPS}
    counts = {g: Counter() for g in GROUPS}
    last_alert, previous, pos = -100, -1, 0
    with gzip.open(OUT/"eligible.csv.gz", "rt", newline="") as f:
        for index, row in enumerate(csv.DictReader(f)):
            t = int(row["issue_t_idx"])
            check(previous < t and 96491 <= t <= 113972 and
                  row["time_start_utc"] == utc(t) and row["release_utc"] == utc(t+1), f"clock {t}")
            previous = t
            densities, flags, changed, lost = exact(row)
            trigger = float(row["J"]) >= manifest["threshold"]
            issued = trigger and t >= last_alert+3
            status = row["status"]
            hit = status == "hit"
            false = status == "false_alarm"
            groups = ["eligible"]
            if args.reference:
                k = t-96432
                check(t == hours[index] and (t in triggers) == trigger and (t in frozen) == issued and
                      tuple(pairs[k-1]) == (int(row["p_old"]), int(row["e_old"])) and
                      tuple(pairs[k]) == (int(row["p_new"]), int(row["e_new"])), f"reference {t}")
            if issued:
                last_alert = t
                groups += ["alerts", "hits" if hit else "false_alarms"]
                detail = alerts[pos]
                pos += 1
                check((hit or false) and all(detail[key] == val for key, val in row.items()), f"alert {t}")
                check(all(close(detail[key], x) for key, x in densities.items()) and
                      all(int(detail[key]) == x for key, x in flags.items()), f"alert arithmetic {t}")
                check(int(detail["old_sample_t_idx"]) == t-12 and detail["old_sample_end_utc"] == utc(t-11),
                      f"old sample {t}")
                if args.reference:
                    a = frozen[t]
                    check(status == a["outcome"] and row["J"] == a["value"] and
                          all(a[k] == detail[k] for k in ("event_t_idx", "lead_end_h", "lead_start_h")),
                          f"alert label {t}")
            else:
                check(status == ("cooldown" if trigger else "below"), f"cooldown {t}")
            for g in groups:
                for key in TERMS:
                    stats[g][key].append(float(row[key]))
                counts[g].update(n=1, triggers=trigger, alerts=issued, hits=hit, false_alarms=false,
                                 changed_support=changed, frames_with_drops=lost > 0, dropped_pairs=lost)
                if trigger:
                    counts[g].update(flags)
    check([counts[g]["n"] for g in GROUPS] == [15070, 128, 11, 117] and
          counts["eligible"]["triggers"] == 143 and pos == 128, "cohort mismatch")
    totals = read("counts.csv")
    check([r["group"] for r in totals] == list(GROUPS), "missing group")
    for row in totals:
        count = counts[row["group"]]
        check(all(int(row[k]) == v for k, v in count.items()), "wrong counts")
        check(close(row["I_gt_half_fraction"], count["I_gt_half"]/count["triggers"]), "wrong fraction")
    summary = read("summary.csv")
    check([(r["group"], r["term"]) for r in summary] == [(g, k) for g in GROUPS for k in TERMS],
          "missing summary term")
    for row in summary:
        samples = stats[row["group"]][row["term"]]
        numbers = [fsum(samples)/len(samples), *quantiles(samples, n=4, method="inclusive")]
        check(int(row["n"]) == len(samples) and all(close(row[k], x) for k, x in
              zip(("mean", "q25", "median", "q75"), numbers)), "wrong summary")
    print("PASS hashes; 15070 rational identities; 143 triggers; 128 alerts; S2 overlap; 4 groups")
    if args.reference:
        print("PASS on delivered physics and jumps: hourly grid, graph counts, triggers, labels and leads")


if __name__ == "__main__":
    main()
