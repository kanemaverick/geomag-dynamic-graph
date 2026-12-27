"""Aggregate checks for limited station updates. No hourly records are reconstructed."""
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
    "bounded": ("C", "S", "U", "B", "BN"),
    "event_loss": ("PC", "PS", "GC", "GS"),
    "persistent": ("S", "M", "T", "P"),
    "drift": ("C", "S", "B", "AC", "AS", "AB"),
}
LOCAL = {
    "bounded": ("B/S", "B/C", "U/S", "B/U", "B/BN", "S/C"),
    "event_loss": ("GS/PS", "GC/PC", "GS/GC", "PS/PC"),
    "persistent": ("T/M", "T/P", "T/S", "M/S"),
    "drift": ("AS/S", "AC/C", "AB/B", "AS/AC", "AB/AC"),
}
PAIRS = tuple((r, a, r, b) for r in LOCAL for s in LOCAL[r] for a, b in [s.split("/")])
DUPLICATES = (("bounded", "C", "drift", "C"), ("bounded", "S", "persistent", "S"),
              ("bounded", "S", "drift", "S"), ("bounded", "B", "drift", "B"))
PRIMARY = PAIRS[:2]
FLOWS = ("opportunity", "fire", "blocked", "early", "k")
RK = ("arm", "year")
DIAG = ("both_opportunity", "no_opportunity", "rank_up", "rank_same", "rank_down",
        "inside", "straddles", "outside", "sum_dk", "sum_rank_gain", "sum_dm",
        "gained", "lost", "lost_without_fire", "lost_blocked",
        "lost_outside", "lost_inside", "lost_straddles", "gain_without_ref_fire",
        "gain_ref_blocked")
DK = ("arm", "ref", "year")


def verify(annual, transitions, flows, diagnostic, historical, earlier):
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
        t = changes(z)
        require([sum(z["n"+i+j] for j in "m012") for i in "m012"] == counts(ref), ("ref", k))
        require([sum(z["n"+i+j] for i in "m012") for j in "m012"] == counts(new), ("model", k))
        require(t["from_zero"]+t["from_miss"]-t["lost"] == new["early"]-ref["early"], k)
    for r, b, s, q in DUPLICATES:
        for y in YEARS:
            require(all(a[r, b, u, y] == a[s, q, u, y] for u in RULES), "duplicate annual")
    old = {(row["arm"], row["rule"], int(row["year"])): {f: int(row[f]) for f in COUNT}
           for row in earlier if row["route"] == "window" and row["arm"] in ("C", "S")}
    require(set(old) == set(product(("C", "S"), RULES, YEARS)), "reference")
    for (arm, u, y), counts_old in old.items():
        require(counts_old == a["bounded", arm, u, y], "R06 reference")
    flow = index(flows, RK, FLOWS, set(product(("C", "S", "B"), YEARS)))
    contrasts = (("S", "C"), ("B", "C"), ("B", "S"))
    diag = index(diagnostic, DK, DIAG, {(b, v, y) for b, v in contrasts for y in YEARS})
    for (b, y), z in flow.items():
        ref = a["bounded", b, "cool3", y]
        require(0 <= z["early"] <= z["fire"] <= z["opportunity"] <= ref["n_events"]
                and z["fire"] <= z["k"] == ref["raw"] and z["early"] == ref["early"]
                and z["blocked"] == z["fire"]-z["early"], ("flow", b, y))
    for (b, v, y), z in diag.items():
        n = z["both_opportunity"]
        require(n == flow[b, y]["opportunity"] == flow[v, y]["opportunity"]
                and n+z["no_opportunity"] == a["bounded", b, "cool3", y]["n_events"], "denominator")
        require(all(z[f] >= 0 for f in DIAG if not f.startswith("sum_")), "negative categories")
        require(z["rank_up"]+z["rank_same"]+z["rank_down"] == n
                and z["inside"]+z["straddles"]+z["outside"] == n, "rank totals")
        require(z["sum_dk"] == n*(flow[b, y]["k"]-flow[v, y]["k"])
                and z["sum_dm"] == z["sum_dk"]+z["sum_rank_gain"], "margin")
        diff = changes(p["bounded", b, "bounded", v, "cool3", y])
        require(z["gained"] == diff["from_zero"] + diff["from_miss"]
                == z["gain_without_ref_fire"] + z["gain_ref_blocked"], "gains")
        require(z["lost"] == diff["lost"] == z["lost_without_fire"] + z["lost_blocked"]
                == z["lost_inside"] + z["lost_outside"] + z["lost_straddles"], "losses")
        require(z["lost_blocked"] <= flow[b, y]["blocked"] and z["gain_ref_blocked"] <= flow[v, y]["blocked"]
                and all(z["lost_"+f] <= z[f] for f in ("inside", "straddles", "outside")), "blocked or ranks")
    return a, p, flow, diag, h


def load(folder):
    files = ("r07_year.csv", "r07_pairs.csv", "r07_flow.csv", "r07_rank.csv",
             "hist_year.csv", "r06_year.csv")
    return verify(*(read(folder/f) for f in files))


def main():
    a, p, flow, diag, h = load(Path(__file__).resolve().parent/"tables")
    print("R07 development", len(a), "annual counts,", len(p), "paired totals,",
          len(flow), "trigger rows,", len(diag), "rank comparisons")
    for r, arms in ARMS.items():
        for arm, u in product(arms, RULES):
            rows = [a[r, arm, u, y] for y in YEARS]
            totals = {f: sum(x[f] for x in rows) for f in COUNT}
            flags = [history(x, h["A", u, y], h["J", u, y]) for x, y in zip(rows, YEARS)]
            failed = {k: [y for y, f in zip(YEARS, flags) if not f[k]] for k in flags[0]}
            print(r, arm, u, totals, "hours", hours(totals), failed)
    for k, u in product(PAIRS, RULES):
        row = compare(a, p, k, u)
        if u != "cool3":
            row.pop("favorable")
        print(k, u, row)
    for arm in ("C", "S", "B"):
        print(arm, {f: sum(flow[arm, y][f] for y in YEARS) for f in FLOWS})
    for b, v in (("S", "C"), ("B", "C"), ("B", "S")):
        print(b, v, {f: sum(diag[b, v, y][f] for y in YEARS) for f in DIAG})
    print("Both primary comparisons favorable:", all(compare(a, p, k)["favorable"] for k in PRIMARY))


if __name__ == "__main__":
    main()
