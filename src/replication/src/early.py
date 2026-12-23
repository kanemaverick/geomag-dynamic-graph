"""Match UCL EPT80 onsets and controls before reading magnetic effects."""
from __future__ import annotations

import bisect
import calendar
from collections import Counter
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import numpy as np

ORIGIN = datetime(1997, 1, 1)
END = datetime(2005, 1, 1)
LIMIT = (END-ORIGIN).days*1440
LAG = np.arange(-60, 81, 5)
OUT = Path("replication_results")
SEED = 20261223
NBOOT = 5000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path, method="sha256"):
    d = hashlib.new(method)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            d.update(block)
    return d.hexdigest()


def write_rows(name, rows):
    with (OUT/name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(name, info):
    (OUT/name).write_text(json.dumps(info, indent=2, allow_nan=False)+"\n", encoding="utf8")


def dt(t):
    return ORIGIN+timedelta(minutes=int(t))


def label(t):
    return dt(t).isoformat(timespec="minutes")+"Z"


def bounds(t):
    # 13 level slots underlying 12 differences at the earliest lag.
    return (t-60)//5*5-65, (t+80)//5*5


def episodes(t, phases, missing):
    """Half-open intervals to the next transition. No extrapolation after the final row."""
    unknown, active = [], []
    for i in range(len(t)-1):
        if missing[i]:
            unknown.append((t[i], t[i+1]))
        if phases[i] == 2:
            active.append((t[i], t[i+1]))
    return unknown, active


def intersects(windows, lo, hi):
    """Intersection of sorted, disjoint half-open episodes with inclusive [lo,hi]."""
    idx = bisect.bisect_right(windows, (hi, float("inf"))) - 1
    return idx >= 0 and windows[idx][1] > lo


def read_catalog(path):
    check(path.stat().st_size == 9232717 and digest(path, "md5") == "82f9fcf273a8d0300492ee3ee7dee848",
          "SOPHIE MD5/size")
    times, phase, flag, star = [], [], [], []
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.reader(f)
        check(next(reader) == ["Date", "Phase", "Flag", "MLT", "MLAT", "SML_change", "SML_min"], "schema")
        for row in reader:
            check(len(row) == 7 and row[0].endswith(":00"), "not minute aligned")
            date = datetime.fromisoformat(row[0][:10].replace("/", "-")+"T"+row[0][11:])
            times.append(int((date-ORIGIN).total_seconds()//60))
            phase.append(int(row[1]))
            flag.append(int(row[2]))
            star.append(any("*" in v for v in row))
    t, p, f, bad = map(np.asarray, [times, phase, flag, star])
    check(set(p) == {1, 2, 3} and set(f) == {0, 1}, "unexpected phase or flag")
    inversion = np.flatnonzero(np.diff(t) <= 0)
    check(np.all(bad[inversion] & bad[inversion+1]), "unresolved time order")
    order = np.argsort(t, kind="stable")
    t, p, f, bad = [x[order] for x in (t, p, f, bad)]
    duplicate = np.r_[False, t[1:] == t[:-1]]
    for i in np.flatnonzero(duplicate):
        check(bad[i] and bad[i-1] and p[i] == p[i-1] and f[i] == f[i-1], "conflicting duplicate")
    gaps, active = episodes(t[~duplicate], p[~duplicate], bad[~duplicate])
    check(t[0] < -180 and t[-1] > LIMIT+90, "SOPHIE coverage")
    full = np.ones(len(t), dtype=bool)
    p2 = p == 2
    prior = np.r_[0, p[:-1]]
    prev = np.full(len(t), -1, dtype=int)
    prev[p2] = np.r_[-1, np.diff(t[p2])]
    masks = [full, p2, p2 & (f==0), p2 & (f==0) & (prior==1)]
    masks.append(masks[-1] & (prev >= 180))
    rows = []
    for scope, mask in [("full", full), ("1997-2004", (t>=0)&(t<LIMIT))] + [
            (str(y), (t >= (datetime(y,1,1)-ORIGIN).days*1440) &
             (t < (datetime(y+1,1,1)-ORIGIN).days*1440)) for y in range(1997, 2005)]:
        rows.append(dict(scope=scope, **{k: int((m & mask).sum()) for k,m in zip(
            ["rows", "phase2", "flag0", "after_phase1", "since_any180"], masks)}))
    meta = dict(md5=digest(path,"md5"), sha256=digest(path), n_rows=len(t),
                star_rows=int(sum(star)), time_reversals=int(len(inversion)), duplicate_times=int(sum(duplicate)),
                star_intervals=[[label(a),label(b)] for a,b in gaps],
                unknown_after_last_phase_start=label(t[-1]),
                star_intervals_in_period=int(sum(b>0 and a<LIMIT for a,b in gaps)))
    events = t[masks[-1] & (t >= 0) & (t < LIMIT)].tolist()
    return events, gaps, active, rows, meta


def candidates(t, gaps, active):
    d = dt(t)
    choices = []
    stats = Counter()
    for day in range(1, calendar.monthrange(d.year,d.month)[1]+1):
        if day == d.day:
            continue
        c = t+(day-d.day)*1440
        lo, hi = bounds(c)
        if lo < 0 or hi > LIMIT:
            stats["boundary"] += 1
        elif intersects(gaps, min(lo,c-90), max(hi,c+90)):
            stats["unknown"] += 1
        elif intersects(active, c-90, c+90):
            stats["expansion"] += 1
        else:
            choices.append(c)
    return sorted(choices, key=lambda c: (abs(c-t),c)), stats


def choose(options):
    occupied, chosen = [], {}
    for t in sorted(options, key=lambda x: (len(options[x]),x)):
        for c in options[t]:
            i = bisect.bisect_left(occupied,c)
            if (not i or c-occupied[i-1]>=180) and (i==len(occupied) or occupied[i]-c>=180):
                chosen[t] = c
                occupied.insert(i,c)
                break
    return chosen


def match(path):
    events, gaps, active, rows, meta = read_catalog(path)
    options, audit = {}, []
    for t in events:
        lo, hi = bounds(t)
        status, rejected = "", Counter()
        if lo < 0 or hi > LIMIT:
            status = "boundary"
        elif intersects(gaps, min(lo,t-180), max(hi,t+90)):
            status = "unknown"
        else:
            options[t], rejected = candidates(t,gaps,active)
        audit.append(dict(event_utc=label(t), id="", control_utc="", status=status,
                          quiet_options=len(options.get(t, [])), day_distance="",
                          floor_delay_min=t%5, first_slot_at_70_offset_min=5-t%5,
                          **{"rejected_"+k:rejected[k] for k in ("boundary","unknown","expansion")}))
    chosen = choose(options)
    pairs = []
    for t,r in zip(events,audit):
        if t in chosen:
            c = chosen[t]
            check(abs(t-c)>=1440 and (t-c)%1440==0 and label(t)[:7]==label(c)[:7], "control mismatch")
            check(not intersects(active,c-90,c+90), "active control")
            pairs.append((t,c))
            r.update(status="matched",control_utc=label(c),day_distance=abs(t-c)//1440,id=f"P{len(pairs):04d}")
        elif not r["status"]:
            r["status"] = "spacing" if options[t] else "no_quiet"
    pairs = np.asarray(pairs, dtype=np.int64)
    separation = np.diff(np.sort(pairs[:,1]))
    check(separation.min() >= 180, "control separation")
    for row in rows[1:]:
        sub = [r for r in audit if row["scope"]=="1997-2004" or r["event_utc"].startswith(row["scope"])]
        for status in ("boundary","unknown","no_quiet","spacing","matched"):
            row[status] = sum(r["status"] == status for r in sub)
        row["matched_days"] = len({r["event_utc"][:10] for r in sub if r["status"]=="matched"})
    rows[0].update({k:"" for k in rows[1] if k not in rows[0]})
    meta.update(min_control_separation_min=int(separation.min()), matched=len(pairs),
                median_control_distance_days=float(np.median(abs(pairs[:,0]-pairs[:,1])/1440)),
                first_70_slot_offsets_min=sorted(set((5-pairs[:,0]%5).tolist())))
    write_rows("pairing.csv",audit)
    write_rows("selection.csv",rows)
    report("catalog.json",meta)
    print("SOPHIE",rows[1],flush=True)
    return pairs
