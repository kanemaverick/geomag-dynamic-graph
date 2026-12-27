"""Audit only aggregate counts for the lead-time ranking experiment."""
import numpy as np
from itertools import product
from pathlib import Path
if __package__:
    from . import check_r06 as base
else:
    import check_r06 as base

YEARS, RULES, KEY, PKEY, COUNT, CELLS = (base.YEARS, base.RULES, base.KEY, base.PKEY,
                                         base.COUNT, base.CELLS)
compare, changes, counts, hours, history = (base.compare, base.changes, base.counts,
                                           base.hours, base.history)
read, require, index = base.read, base.require, base.index
ARMS = {
    "timing": ("A", "F", "X", "T", "N", "M"),
    "rivals": ("T", "M", "H", "E", "D"),
    "sectors": ("M", "C", "B", "S", "L", "Y24"),
    "phase": ("F", "M", "FR", "MR", "FS", "MS"),
}
LOCAL = {
    "timing": ("M/F", "M/X", "M/T", "M/N", "T/X", "N/X", "M/A"),
    "rivals": ("M/T", "M/H", "D/M", "E/T", "D/E", "H/T"),
    "sectors": ("C/M", "B/C", "S/C", "S/B", "S/L", "S/Y24"),
    "phase": ("MR/M", "MS/M", "FR/F", "FS/F", "MR/FR", "MS/FS"),
}
PAIRS = tuple((r, a, r, b) for r in LOCAL for s in LOCAL[r] for a, b in [s.split("/")])
DUPLICATES = (("timing", "M", "rivals", "M"), ("timing", "M", "sectors", "M"),
              ("timing", "M", "phase", "M"), ("timing", "F", "phase", "F"),
              ("timing", "T", "rivals", "T"))
PRIMARY = PAIRS[:2]
STATION = tuple(k for k in PAIRS if k[:2] == ("sectors", "S"))
HPAIRS = tuple(("timing", "M", "history", b) for b in ("HIST_A", "J"))
RK = ("arm", "year")
RANKED = ARMS["timing"]
OVERLAP = ("common_raw", "common_issued", "common_false")
FLOW = ("no_chance", "no_trigger", "blocked", "early")
RACE = ("comparable", "higher", "equal", "lower")
RCOUNT = ("tied", "selected_tied", "issued", "early", "two", "hits", "false")
BKEY = PKEY[:-1]
INTERVAL = ("min_omit", "d_raw", "d_issued", "pass_r09", "pass_r10") + tuple(
    m+"_"+side for m in base.DELTA + ("issued",) for side in ("lo", "hi"))
FILES = ("year", "pairs", "overlap", "flow", "rank", "race", "intervals")


def historical(a, h, k, rule="cool3"):
    r, arm, _, ref = k
    annual = []
    for y in YEARS:
        x = a[r, arm, rule, y]
        v = h["A" if ref == "HIST_A" else ref, rule, y]
        annual.append([x[f] - v[f] for f in base.DELTA[:3]] + [hours(x) - hours(v)])
    de, dh, df, dt = map(sum, zip(*annual))
    up = [y for y, row in zip(YEARS, annual) if row[2] > 0]
    omit = [de - row[0] for row in annual]
    ok = rule == "cool3" and de > 0 and dh >= 0 and not up and min(omit) > 0
    return dict(delta=(de, dh, df, dt), annual=annual, false_up=up, omit=omit, favorable=ok)


def result(a, p, h, k, rule="cool3"):
    r, b, s, q = k
    stats = compare(a, p, k, rule) if k in PAIRS else historical(a, h, k, rule)
    gross = []
    for y in YEARS:
        left = a[r, b, rule, y]
        right = h["A" if q == "HIST_A" else q, rule, y] if s == "history" else a[s, q, rule, y]
        gross.append((left["raw"]-right["raw"], left["issued"]-right["issued"]))
    raw, issued = map(sum, zip(*gross))
    return dict(**stats, gross=gross, d_raw=raw, d_issued=issued,
                pass_r10=stats["favorable"] and issued <= 0)


def intervals(a, p, h):
    """Pair years across arms. A zero flag on the secondary rule is not a decision."""
    draw = np.random.Generator(np.random.PCG64(20261227)).integers(0, 7, (20000, 7))
    for k, rule in product(PAIRS + HPAIRS, RULES):
        row = result(a, p, h, k, rule)
        dif = [x + [z[1]] for x, z in zip(row["annual"], row["gross"])]
        sampled = np.asarray(dif)[draw].sum(axis=1)
        limits = np.quantile(sampled, [.025, .975], axis=0, method="linear")
        flags = tuple(int(row[v]) for v in ("favorable", "pass_r10"))
        yield dict(zip(BKEY + INTERVAL, (*k, rule, min(row["omit"]), row["d_raw"],
                                        row["d_issued"], *flags, *limits.T.flat)))


def verify(annual, transitions, overlap, flow, ranking, races, ci,
           historical, reference):
    ids = [(r, a) for r, arms in ARMS.items() for a in arms]
    a = index(annual, KEY, COUNT, {(*k, u, y) for k, u, y in product(ids, RULES, YEARS)})
    p = index(transitions, PKEY, CELLS, {(*k, u, y) for k, u, y in product(PAIRS, RULES, YEARS)})
    h = {}
    for row in historical:
        y = int(row["year"])
        if y not in YEARS or row["rule"] not in RULES:
            continue
        k = (row["model"], row["rule"], y)
        require(k not in h, k)
        h[k] = {f: int(row["n" if f == "n_events" else f]) for f in COUNT}
    require(set(h) == set(product(("A", "J"), RULES, YEARS)), "history")
    for k, x in a.items():
        r, b, rule, y = k
        require(all(x[f] == h["A", "cool3", y][f] for f in ("n_events", "n_eligible")), k)
        require(min(x.values()) >= 0 and min(counts(x)) >= 0 and x["hits"]+x["missed"] == x["n_events"]
                and x["hits"]+x["false"] == x["issued"] <= x["raw"] <= x["n_eligible"]
                and x["raw_bad"] <= x["raw"] and x["g_false"]+x["other_false"] == x["false"], k)
        require(all(x[f] == a[r, b, "cool3", y][f] for f in ("raw", "raw_bad")), k)
    for k, z in p.items():
        r, b, s, q, rule, y = k
        ref, new = a[s, q, rule, y], a[r, b, rule, y]
        require(min(z.values()) >= 0, k)
        t = changes(z)
        require([sum(z["n"+i+j] for j in "m012") for i in "m012"] == counts(ref), ("ref", k))
        require([sum(z["n"+i+j] for i in "m012") for j in "m012"] == counts(new), ("model", k))
        require(t["from_zero"]+t["from_miss"]-t["lost"] == new["early"]-ref["early"], k)
    for r, b, s, q in DUPLICATES:
        for y in YEARS:
            require(all(a[r, b, u, y] == a[s, q, u, y] for u in RULES), "duplicate annual")
    for rows, route, arm, target in ((reference, "fusion", "A", "A"),
                                      (reference, "fusion", "F", "F")):
        old = {}
        for row in rows:
            if row["route"] == route and row["arm"] == arm:
                key = (row["rule"], int(row["year"]))
                require(key not in old, "duplicate reference")
                old[key] = {f: int(row[f]) for f in COUNT}
        require(set(old) == set(product(RULES, YEARS)), "reference")
        for (u, y), values in old.items():
            require(values == a["timing", target, u, y], "previous reference")
    ov = index(overlap, PKEY, OVERLAP, set(p))
    for k, z in ov.items():
        r, b, s, q, rule, y = k
        left, ref = a[r, b, rule, y], a[s, q, rule, y]
        shared, sent, false = (z[field] for field in OVERLAP)
        require(0 <= false <= sent <= shared, "timestamp intersections")
        for f, v in zip(("raw", "issued", "false"), (shared, sent, false)):
            require(v <= min(left[f], ref[f]), f)
        require(shared == ov[r, b, s, q, "cool3", y]["common_raw"], "same triggers")
        require(false >= sent - left["hits"] - ref["hits"], "false intersection")
    for u, y in product(RULES, YEARS):
        left = ("timing", "M", "timing", "T", u, y)
        right = ("rivals", "M", "rivals", "T", u, y)
        require(p[left] == p[right] and ov[left] == ov[right], "duplicate M/T")
    keys = set(product(RANKED, YEARS))
    stages = index(flow, RK, FLOW, keys)
    race = index(races, RK, RACE, keys)
    for (arm, y), z in stages.items():
        v = a["timing", arm, "cool3", y]
        require(min(z.values()) >= 0 and sum(z.values()) == v["n_events"]
                and z["early"] == v["early"] and z["no_chance"] == stages["A", y]["no_chance"],
                "early opportunity")
        d = race[arm, y]
        require(min(d.values()) >= 0 and d["comparable"] == d["higher"]+d["equal"]+d["lower"]
                and d["comparable"] <= v["n_events"]-z["no_chance"]
                and d["comparable"] == race["A", y]["comparable"], "within-event ranking")
    rank = index(ranking, RK, RCOUNT, set(product(RANKED, YEARS)))
    for (arm, y), x in rank.items():
        v = a["timing", arm, "cool3", y]
        require(1 <= x["selected_tied"] <= min(16, x["tied"]) <= v["n_eligible"], "rank ties")
        require(x["tied"] <= v["n_eligible"] and 0 <= x["two"] <= x["early"] <= x["hits"]
                <= v["n_events"] and x["hits"] + x["false"] == x["issued"] == 16
                and x["false"] >= 0, "offline rank")
    expected = {tuple(x[k] for k in BKEY): x for x in intervals(a, p, h)}
    seen = set()
    for x in ci:
        key = tuple(x[k] for k in BKEY)
        require(set(x) == set(BKEY + INTERVAL) and key in expected and key not in seen, "bootstrap keys")
        require(all(float(x[k]) == expected[key][k] for k in INTERVAL), "intervals")
        seen.add(key)
    require(seen == set(expected), "bootstrap coverage")
    return a, p, stages, rank, h, ov, race


def load(folder):
    files = tuple("r11_" + f + ".csv" for f in FILES)
    refs = ("hist_year.csv", "r10_year.csv")
    return verify(*(read(folder/f) for f in files + refs))


def main():
    a, p, stages, rank, h, ov, race = load(Path(__file__).resolve().parent/"tables")
    print("R11 development", len(a), "annual counts,", len(p), "paired totals,",
          len(rank), "offline ranks,", len(ov), "overlaps")
    for route, arms in ARMS.items():
        for arm, rule in product(arms, RULES):
            rows = [a[route, arm, rule, y] for y in YEARS]
            totals = {f: sum(x[f] for x in rows) for f in COUNT}
            flags = [history(x, h["A", rule, y], h["J", rule, y]) for x, y in zip(rows, YEARS)]
            failed = {k: [y for y, f in zip(YEARS, flags) if not f[k]] for k in flags[0]}
            print(route, arm, rule, totals, "hours", hours(totals), failed)
    for k, rule in product(PAIRS + HPAIRS, RULES):
        print(k, rule, result(a, p, h, k, rule))
    for label, keys in (("primary", PRIMARY), ("latest station", STATION), ("historical J", HPAIRS[1:])):
        print(label, all(result(a, p, h, k)["pass_r10"] for k in keys))


if __name__ == "__main__":
    main()
