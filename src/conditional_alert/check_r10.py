"""Audit only aggregate counts for the alert-budget experiment."""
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
    "fusion": ("A", "Q", "F", "V", "G", "P", "U"),
    "negatives": ("V", "K", "N", "D"),
    "station": ("P", "G", "L", "T", "PM", "GM"),
    "budget": ("F", "V", "R", "I", "B"),
}
LOCAL = {
    "fusion": ("P/A", "P/F", "P/V", "P/U", "U/F", "P/Q"),
    "negatives": ("N/V", "N/K", "N/D", "D/V", "K/V"),
    "station": ("P/G", "P/L", "P/T", "P/PM", "PM/GM", "G/GM"),
    "budget": ("V/F", "V/R", "V/I", "R/F", "I/F", "B/V"),
}
PAIRS = tuple((r, a, r, b) for r in LOCAL for s in LOCAL[r] for a, b in [s.split("/")])
DUPLICATES = (("fusion", "F", "budget", "F"), ("fusion", "V", "budget", "V"),
              ("fusion", "V", "negatives", "V"), ("fusion", "P", "station", "P"),
              ("fusion", "G", "station", "G"))
SAME_SCORE = (("fusion", "P", "fusion", "U"), ("fusion", "F", "fusion", "V"),
              *(("budget", "F", "budget", b) for b in ("R", "I", "B")))
PRIMARY = (PAIRS[0], PAIRS[2])
FOCUS = PAIRS[:3]
STATION = tuple(k for k in PAIRS if k[0] == "station" and k[3] in ("G", "L", "T"))
HPAIRS = tuple(("fusion", "P", "history", b) for b in ("HIST_A", "J"))
RK = ("arm", "year")
RANKED = ("A", "Q", "F", "G", "P")
DIAG = ("A", "Q", "F", "V", "G", "P")
BINS = ("previous", "next3_6", "next7_24", "none24", "short")
PARTS = tuple(k+"_"+b for k in ("new", "removed", "same") for b in BINS)
OVERLAP = ("common_raw", "common_issued", "common_false")
BK = ("route", "arm", "year")
BCOUNT = tuple(p+"_"+m for p in ("anchor", "cap", "val", "eval")
               for m in ("raw", "issued", "false"))
RCOUNT = ("tied", "selected_tied", "issued", "early", "two", "hits", "false")
BKEY = PKEY[:-1]
INTERVAL = ("min_omit", "d_raw", "d_issued", "pass_r09", "pass_r10", "retain_f") + tuple(
    m+"_"+side for m in base.DELTA + ("issued",) for side in ("lo", "hi"))
FILES = ("year", "pairs", "overlap", "budget", "rank", "false", "changes", "intervals")


def caps(arm, anchor):
    """The ordinary raw/false limits remain. 104 issued is implied by 104 raw."""
    r, n, f = anchor
    if arm in ("A", "Q", "F", "U"):
        return 104, 104, 10
    if arm == "R":
        return r, 104, 10
    if arm == "I":
        return 104, n, 10
    return r, n, f if arm == "B" else 10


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
    early, hits, false, _ = stats["delta"]
    keep = (rule == "cool3" and k == PAIRS[1] and early >= 0 and hits >= 0
            and not stats["false_up"] and false < 0 and issued <= 0)
    return dict(**stats, gross=gross, d_raw=raw, d_issued=issued,
                pass_r10=stats["favorable"] and issued <= 0, retain_f=keep)


def intervals(a, p, h):
    """Pair years across arms. A zero flag on the secondary rule is not a decision."""
    draw = np.random.Generator(np.random.PCG64(20261227)).integers(0, 7, (20000, 7))
    for k, rule in product(PAIRS + HPAIRS, RULES):
        row = result(a, p, h, k, rule)
        dif = [x + [z[1]] for x, z in zip(row["annual"], row["gross"])]
        sampled = np.asarray(dif)[draw].sum(axis=1)
        limits = np.quantile(sampled, [.025, .975], axis=0, method="linear")
        flags = tuple(int(row[v]) for v in ("favorable", "pass_r10", "retain_f"))
        yield dict(zip(BKEY + INTERVAL, (*k, rule, min(row["omit"]), row["d_raw"],
                                        row["d_issued"], *flags, *limits.T.flat)))


def verify(annual, transitions, overlap, budgets, ranking, categories, stages, ci,
           historical, earlier, latest, fusion):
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
                                      (latest, "sectors", "Q", "Q"),
                                      (fusion, "fusion", "F", "F")):
        old = {}
        for row in rows:
            if row["route"] == route and row["arm"] == arm:
                key = (row["rule"], int(row["year"]))
                require(key not in old, "duplicate reference")
                old[key] = {f: int(row[f]) for f in COUNT}
        require(set(old) == set(product(RULES, YEARS)), "reference")
        for (u, y), values in old.items():
            require(values == a["fusion", target, u, y], "previous reference")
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
    budget = index(budgets, BK, BCOUNT, {(*k, y) for k, y in product(ids, YEARS)})
    for (r, arm, y), z in budget.items():
        anchor = tuple(z["anchor_"+m] for m in ("raw", "issued", "false"))
        ref = budget["fusion", "A", y]
        require(anchor == tuple(ref["val_"+m] for m in ("raw", "issued", "false")), "anchor")
        require(0 <= z["val_false"] <= z["val_issued"] <= z["val_raw"], "validation")
        for m, cap in zip(("raw", "issued", "false"), caps(arm, anchor)):
            require(z["val_"+m] <= z["cap_"+m] == cap, "validation cap")
            require(z["eval_"+m] == a[r, arm, "cool3", y][m], "out of year")
    for r, b, s, q in DUPLICATES:
        for y in YEARS:
            require(budget[r, b, y] == budget[s, q, y], "duplicate budget")
    rank = index(ranking, RK, RCOUNT, set(product(RANKED, YEARS)))
    for (arm, y), x in rank.items():
        v = a["fusion", arm, "cool3", y]
        require(1 <= x["selected_tied"] <= min(16, x["tied"]) <= v["n_eligible"], "rank ties")
        require(x["tied"] <= v["n_eligible"] and 0 <= x["two"] <= x["early"] <= x["hits"]
                <= v["n_events"] and x["hits"] + x["false"] == x["issued"] == 16
                and x["false"] >= 0, "offline rank")
    bins = index(categories, RK, BINS, set(product(DIAG, YEARS)))
    for (b, y), x in bins.items():
        require(min(x.values()) >= 0 and sum(x.values()) == a["fusion", b, "cool3", y]["false"],
                "false calendar")
    drift = index(stages, ("arm", "ref", "year"), PARTS, {(b, q, y) for _, b, _, q in FOCUS
                                                            for y in YEARS})
    for (b, q, y), x in drift.items():
        require(min(x.values()) >= 0, "parts")
        require(sum(x["same_"+f] for f in BINS) ==
                ov["fusion", b, "fusion", q, "cool3", y]["common_false"], "shared")
        for label in BINS:
            require(x["new_"+label] + x["same_"+label] == bins[b, y][label], "new")
            require(x["removed_"+label] + x["same_"+label] == bins[q, y][label], "removed")
    expected = {tuple(x[k] for k in BKEY): x for x in intervals(a, p, h)}
    seen = set()
    for x in ci:
        key = tuple(x[k] for k in BKEY)
        require(set(x) == set(BKEY + INTERVAL) and key in expected and key not in seen, "bootstrap keys")
        require(all(float(x[k]) == expected[key][k] for k in INTERVAL), "intervals")
        seen.add(key)
    require(seen == set(expected), "bootstrap coverage")
    return a, p, budget, rank, h, ov, bins, drift


def load(folder):
    files = tuple("r10_" + f + ".csv" for f in FILES)
    refs = ("hist_year.csv", "r05_year.csv", "r08_year.csv", "r09_year.csv")
    return verify(*(read(folder/f) for f in files + refs))


def main():
    a, p, budget, rank, h, ov, bins, drift = load(Path(__file__).resolve().parent/"tables")
    print("R10 development", len(a), "annual counts,", len(p), "paired totals,",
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
    print("Retain F and reduce false alerts", result(a, p, h, PAIRS[1])["retain_f"])


if __name__ == "__main__":
    main()
