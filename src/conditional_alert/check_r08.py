"""Aggregate checks for sector and pooled station updates. No hourly records are reconstructed."""
from itertools import product
import math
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
    "sectors": ("C", "M", "P", "Q", "B", "PQ"),
    "residual": ("C", "M", "P", "Q"),
    "placebo": ("Q", "Q4", "N42", "N137", "N2026"),
    "wind": ("Mg", "Pa", "Pg", "Qa", "Qg"),
}
LOCAL = {
    "sectors": ("Q/P", "Q/C", "Q/M", "Q/B", "P/M", "M/C", "PQ/P"),
    "residual": ("Q/P", "Q/C", "Q/M", "P/M"),
    "placebo": ("Q/N42", "Q/N137", "Q/N2026", "Q4/Q"),
    "wind": ("Qg/Qa", "Qg/Pg", "Pg/Pa", "Qg/Mg"),
}
PAIRS = tuple((r, a, r, b) for r in LOCAL for s in LOCAL[r] for a, b in [s.split("/")])
DUPLICATES = (("sectors", "Q", "placebo", "Q"),)
PRIMARY = PAIRS[:2]
FLOWS = ("opportunity", "fire", "blocked", "early", "k")
RK = ("arm", "year")
DIAG = ("both_opportunity", "no_opportunity", "rank_up", "rank_same", "rank_down",
        "inside", "straddles", "outside", "sum_dk", "sum_rank_gain", "sum_dm",
        "gained", "lost", "lost_without_fire", "lost_blocked",
        "lost_outside", "lost_inside", "lost_straddles", "gain_without_ref_fire",
        "gain_ref_blocked")
DK = ("arm", "ref", "year")


def verify(annual, transitions, flows, diagnostic, historical, earlier, continuous):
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
    for rows, route, arms, target in ((earlier, "bounded", ("C", "B"), "sectors"),
                                      (continuous, "continuous", ("C",), "residual")):
        old = {}
        for row in rows:
            if row["route"] == route and row["arm"] in arms:
                key = (row["arm"], row["rule"], int(row["year"]))
                require(key not in old, "duplicate reference")
                old[key] = {f: int(row[f]) for f in COUNT}
        require(set(old) == set(product(arms, RULES, YEARS)), "reference")
        for (arm, u, y), counts_old in old.items():
            require(counts_old == a[target, arm, u, y], "previous reference")
    flow = index(flows, RK, FLOWS, set(product(("C", "P", "Q"), YEARS)))
    contrasts = (("Q", "P"), ("Q", "C"))
    diag = index(diagnostic, DK, DIAG, {(b, v, y) for b, v in contrasts for y in YEARS})
    for (b, y), z in flow.items():
        ref = a["sectors", b, "cool3", y]
        require(0 <= z["early"] <= z["fire"] <= z["opportunity"] <= ref["n_events"]
                and z["fire"] <= z["k"] == ref["raw"] and z["early"] == ref["early"]
                and z["blocked"] == z["fire"]-z["early"], ("flow", b, y))
    for (b, v, y), z in diag.items():
        n = z["both_opportunity"]
        require(n == flow[b, y]["opportunity"] == flow[v, y]["opportunity"]
                and n+z["no_opportunity"] == a["sectors", b, "cool3", y]["n_events"], "denominator")
        require(all(z[f] >= 0 for f in DIAG if not f.startswith("sum_")), "negative categories")
        require(z["rank_up"]+z["rank_same"]+z["rank_down"] == n
                and z["inside"]+z["straddles"]+z["outside"] == n, "rank totals")
        require(z["sum_dk"] == n*(flow[b, y]["k"]-flow[v, y]["k"])
                and z["sum_dm"] == z["sum_dk"]+z["sum_rank_gain"], "margin")
        diff = changes(p["sectors", b, "sectors", v, "cool3", y])
        require(z["gained"] == diff["from_zero"] + diff["from_miss"]
                == z["gain_without_ref_fire"] + z["gain_ref_blocked"], "gains")
        require(z["lost"] == diff["lost"] == z["lost_without_fire"] + z["lost_blocked"]
                == z["lost_inside"] + z["lost_outside"] + z["lost_straddles"], "losses")
        require(z["lost_blocked"] <= flow[b, y]["blocked"] and z["gain_ref_blocked"] <= flow[v, y]["blocked"]
                and all(z["lost_"+f] <= z[f] for f in ("inside", "straddles", "outside")), "blocked or ranks")
    return a, p, flow, diag, h


HORIZONS = ("-1", "0", "1", "2", "net3")
GROUPS = ("sync", "ready_zero", "unready", "no_chance")
GKEY = ("arm", "ref", "rule", "group", "year")
EVENT = ("events", "q_early", "ref_early", "kept", "gained", "lost")
HOURLY = ("eligible", "q_false", "ref_false")


def verify_errors(rows, a):
    out = index(rows, ("arm", "horizon", "year"), ("n", "sae", "sse"),
                set(product(ARMS["residual"], HORIZONS, YEARS)))
    for (arm, h, y), x in out.items():
        n, sae, sse = x["n"], x["sae"], x["sse"]
        require(n == out["C", "-1", y]["n"] and 0 < n <= a["residual", arm, "cool3", y]["n_eligible"],
                "complete common rows")
        require(all(math.isfinite(v) and v >= 0 for v in (sae, sse)), "absolute and squared errors")
        require(sae * sae <= n * sse * (1 + 1.e-10) and sse <= sae * sae * (1 + 1.e-10), "error sums")
        if h == "net3":
            for key, transform in (("sae", float), ("sse", math.sqrt)):
                left, right, diff = (transform(out[arm, j, y][key]) for j in ("-1", "2", h))
                require(abs(left - right) - 1.e-7 <= diff <= left + right + 1.e-7, "endpoint difference")
    require(sum(out["C", "-1", y]["n"] for y in YEARS) == 56435, "complete rows")
    return out


def pooled(metrics, arm, horizon):
    values = [metrics[arm, horizon, y] for y in YEARS]
    n = sum(x["n"] for x in values)
    return n, sum(x["sae"] for x in values)/n, math.sqrt(sum(x["sse"] for x in values)/n)


def verify_groups(rows, a, p, flow):
    grouped = {}
    for z in rows:
        k = (*(z[f] for f in GKEY[:-1]), int(z["year"]))
        require(set(z) == set(GKEY + EVENT + HOURLY) and k not in grouped, "group schema")
        absent = k[3] == "no_chance"
        if absent:
            require(all(z[f] == "NA" for f in HOURLY), "no hour for missing opportunity")
        d = {f: int(z[f]) for f in EVENT + (() if absent else HOURLY)}
        require(min(d.values()) >= 0, "negative category")
        require(d["kept"] + d["gained"] == d["q_early"] and d["kept"] + d["lost"] == d["ref_early"]
                and d["q_early"] + d["lost"] <= d["events"], "early identity")
        if absent:
            require(d["q_early"] == d["ref_early"] == 0, "no early without opportunity")
        else:
            require(max(d["q_false"], d["ref_false"]) <= d["eligible"], "hour denominator")
        grouped[k] = d
    require(set(grouped) == set(product(("Q",), ("P", "C"), RULES, GROUPS, YEARS)), "group coverage")
    for v, u, y in product(("P", "C"), RULES, YEARS):
        block = [grouped["Q", v, u, g, y] for g in GROUPS]
        q, ref = a["sectors", "Q", u, y], a["sectors", v, u, y]
        swaps = changes(p["sectors", "Q", "sectors", v, u, y])
        wanted = (q["n_events"], q["early"], ref["early"], q["early"] - swaps["from_miss"] - swaps["from_zero"],
                  swaps["from_miss"] + swaps["from_zero"], swaps["lost"], q["n_eligible"], q["false"], ref["false"])
        require(tuple(sum(x.get(f, 0) for x in block) for f in EVENT + HOURLY) == wanted, "group totals")
        require(sum(x["events"] for x in block[:3]) == flow["Q", y]["opportunity"], "early opportunities")
        for g, x in zip(GROUPS, block):
            other = grouped["Q", "P", u, g, y]
            same = grouped["Q", "P", "cool3", g, y]
            require(all(x.get(f) == other.get(f) for f in ("events", "q_early", "eligible", "q_false"))
                    and all(x.get(f) == same.get(f) for f in ("events", "eligible")), "common margins")
    return grouped


def load(folder):
    files = ("r08_year.csv", "r08_pairs.csv", "r08_flow.csv", "r08_rank.csv",
             "hist_year.csv", "r07_year.csv", "r06_year.csv")
    a, p, flow, diag, h = verify(*(read(folder/f) for f in files))
    metrics = verify_errors(read(folder/"r08_errors.csv"), a)
    groups = verify_groups(read(folder/"r08_groups.csv"), a, p, flow)
    return a, p, flow, diag, h, metrics, groups


def main():
    a, p, flow, diag, h, metrics, groups = load(Path(__file__).resolve().parent/"tables")
    print("R08 development", len(a), "annual counts,", len(p), "paired totals,",
          len(flow), "trigger rows,", len(diag), "rank comparisons,", len(metrics), "errors,", len(groups), "groups")
    for arm, hz in product(ARMS["residual"], HORIZONS):
        print(arm, hz, "n, MAE, RMSE", pooled(metrics, arm, hz))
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
    for arm in ("C", "P", "Q"):
        print(arm, {f: sum(flow[arm, y][f] for y in YEARS) for f in FLOWS})
    for b, v in (("Q", "P"), ("Q", "C")):
        print(b, v, {f: sum(diag[b, v, y][f] for y in YEARS) for f in DIAG})
    print("Both primary comparisons favorable:", all(compare(a, p, k)["favorable"] for k in PRIMARY))


if __name__ == "__main__":
    main()
