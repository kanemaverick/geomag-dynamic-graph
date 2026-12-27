"""Audit only aggregate counts for the forward risk-fusion experiment."""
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
    "fusion": ("A", "Q", "L", "F", "FE", "FH"),
    "thresholds": ("S50", "M50", "S3", "M3"),
    "ablation": ("F", "F_AV", "F_UQ", "F_UV"),
    "driver": ("F", "D0", "D1", "D2"),
}
LOCAL = {
    "fusion": ("F/A", "F/Q", "F/L", "F/FE", "F/FH"),
    "thresholds": ("S3/S50", "M3/M50", "S3/M3", "S50/M50"),
    "ablation": ("F/F_AV", "F/F_UQ", "F/F_UV", "F_AV/F_UV", "F_UQ/F_UV"),
    "driver": ("D1/D0", "D1/D2", "D1/F", "D0/F"),
}
PAIRS = tuple((r, a, r, b) for r in LOCAL for s in LOCAL[r] for a, b in [s.split("/")])
DUPLICATES = (("fusion", "F", "ablation", "F"), ("fusion", "F", "driver", "F"))
PRIMARY = PAIRS[:2]
HPAIRS = tuple(("fusion", "F", "history", b) for b in ("HIST_A", "J"))
FLOWS = ("no_opportunity", "not_triggered", "blocked", "early", "opportunity", "fire", "k")
RK = ("arm", "year")
BINS = ("both", "a_only", "q_only", "neither")
OUTCOMES = ("events", "missed", "zero", "one", "two")
OVERLAP = ("common_raw", "common_issued", "common_false")
BKEY = PKEY[:-1]
INTERVAL = ("min_omit",) + tuple(m + "_" + side for m in base.DELTA for side in ("lo", "hi"))
FILES = ("year", "pairs", "flow", "groups", "overlap", "intervals")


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


def intervals(a, p, h):
    """Apply the same year draws to all arms and both reporting rules."""
    draw = np.random.Generator(np.random.PCG64(20261227)).integers(0, 7, (20000, 7))
    for k, rule in product(PAIRS + HPAIRS, RULES):
        row = compare(a, p, k, rule) if k in PAIRS else historical(a, h, k, rule)
        sampled = np.asarray(row["annual"])[draw].sum(axis=1)
        limits = np.quantile(sampled, [.025, .975], axis=0, method="linear")
        yield dict(zip(BKEY + INTERVAL, (*k, rule, min(row["omit"]), *limits.T.flat)))


def verify(annual, transitions, flows, grouped, overlap, ci, historical, earlier, latest):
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
    for rows, route, arm, target in ((earlier, "station_context", "additive", "A"),
                                      (latest, "sectors", "Q", "Q")):
        old = {}
        for row in rows:
            if row["route"] == route and row["arm"] == arm:
                key = (row["rule"], int(row["year"]))
                require(key not in old, "duplicate reference")
                old[key] = {f: int(row[f]) for f in COUNT}
        require(set(old) == set(product(RULES, YEARS)), "reference")
        for (u, y), values in old.items():
            require(values == a["fusion", target, u, y], "previous reference")
    flow = index(flows, RK, FLOWS, set(product(("A", "Q", "F"), YEARS)))
    for (arm, y), z in flow.items():
        x = a["fusion", arm, "cool3", y]
        require(z["no_opportunity"] == x["n_events"] - z["opportunity"] and
                z["not_triggered"] == z["opportunity"] - z["fire"], "disjoint counts")
        require(x["early"] == z["early"] == z["fire"] - z["blocked"], "blocked")
        require(0 <= z["early"] <= z["fire"] <= z["opportunity"] <= x["n_events"], "flow")
        require(x["raw"] == z["k"] >= z["fire"] and
                z["opportunity"] == flow["F", y]["opportunity"], "calendar")
    groups = index(grouped, ("group", "rule", "year"), OUTCOMES, set(product(BINS, RULES, YEARS)))
    for u, y in product(RULES, YEARS):
        block = [groups[g, u, y] for g in BINS]
        for x in block:
            require(min(x.values()) >= 0 and x["events"] == sum(x[b] for b in OUTCOMES[1:]), "group")
        require([sum(x[b] for x in block) for b in OUTCOMES[1:]] ==
                counts(a["fusion", "F", u, y]), "F margins")
        for i, key in enumerate(PRIMARY, 1):
            margins = [sum(block[j][v] for j in (0, i)) for v in OUTCOMES[1:]]
            t = p[(*key, u, y)]
            require(margins == [t["n1"+j] + t["n2"+j] for j in "m012"], "conditional margins")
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
    expected = {tuple(x[k] for k in BKEY): x for x in intervals(a, p, h)}
    seen = set()
    for x in ci:
        key = tuple(x[k] for k in BKEY)
        require(set(x) == set(BKEY + INTERVAL) and key in expected and key not in seen, "bootstrap keys")
        require(all(float(x[k]) == expected[key][k] for k in INTERVAL), "intervals")
        seen.add(key)
    require(seen == set(expected), "bootstrap coverage")
    return a, p, flow, groups, h, ov


def load(folder):
    files = tuple("r09_" + f + ".csv" for f in FILES)
    return verify(*(read(folder/f) for f in files + ("hist_year.csv", "r05_year.csv", "r08_year.csv")))


def main():
    a, p, flow, groups, h, ov = load(Path(__file__).resolve().parent/"tables")
    print("R09 development", len(a), "annual counts,", len(p), "paired totals,",
          len(flow), "trigger rows,", len(groups), "groups,", len(ov), "overlaps")
    for route, arms in ARMS.items():
        for arm, rule in product(arms, RULES):
            rows = [a[route, arm, rule, y] for y in YEARS]
            totals = {f: sum(x[f] for x in rows) for f in COUNT}
            flags = [history(x, h["A", rule, y], h["J", rule, y]) for x, y in zip(rows, YEARS)]
            failed = {k: [y for y, f in zip(YEARS, flags) if not f[k]] for k in flags[0]}
            print(route, arm, rule, totals, "hours", hours(totals), failed)
    for k, rule in product(PAIRS + HPAIRS, RULES):
        x = compare(a, p, k, rule) if k in PAIRS else historical(a, h, k, rule)
        if rule != "cool3":
            x.pop("favorable")
        print(k, rule, x)
    print("Both primary comparisons favorable:", all(compare(a, p, k)["favorable"] for k in PRIMARY))
    print("F vs J favorable:", historical(a, h, HPAIRS[1])["favorable"])


if __name__ == "__main__":
    main()
