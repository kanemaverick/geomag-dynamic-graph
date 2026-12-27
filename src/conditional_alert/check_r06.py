"""Recompute the aggregate comparisons for the one-hour station experiment.

Event identity, clock integrity and fitted model provenance require the offline records.
"""
import csv
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path

YEARS = tuple(range(2015, 2022))
RULES = ("cool3", "merge24_same_raw")
ARMS = {
    "continuous": ("W", "L", "C", "S", "D"),
    "window": ("W", "L", "C", "S"),
    "background": ("S", "D", "Pnear", "Pfar", "N42", "C"),
    "early_loss": ("EC", "ES", "ED", "HS", "HD"),
}
LOCAL = {
    "continuous": ("S/C", "D/S", "D/C", "S/L", "C/L", "S/W"),
    "window": ("S/C", "S/L", "C/L", "S/W"),
    "background": ("D/S", "D/C", "D/Pnear", "D/Pfar", "S/N42", "D/N42"),
    "early_loss": ("ES/HS", "ED/HD", "ES/EC", "ED/ES", "ED/EC"),
}
CROSS = (("window", "C", "continuous", "C"), ("window", "S", "continuous", "S"),
         ("background", "D", "continuous", "D"), ("early_loss", "EC", "window", "C"))
PAIRS = tuple((r, a, r, b) for r in LOCAL for s in LOCAL[r] for a, b in [s.split("/")]) + CROSS
DUPLICATES = (("window", "C", "background", "C"), ("window", "S", "background", "S"),
              ("window", "S", "early_loss", "HS"), ("background", "D", "early_loss", "HD"))
KEY = ("route", "arm", "rule", "year")
PKEY = ("route", "arm", "ref_route", "ref", "rule", "year")
MKEY = ("route", "arm", "horizon", "year")
COUNT = ("n_events", "n_eligible", "raw", "raw_bad", "issued", "early", "two", "hits", "missed",
         "false", "g_false", "other_false")
CELLS = tuple("n" + u + v for u in "m012" for v in "m012")
METRICS = ("n", "sae", "sse")
DELTA = ("early", "hits", "false", "hours")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, keys, fields, wanted):
    out = {}
    for row in rows:
        key = (*(row[k] for k in keys[:-1]), int(row["year"]))
        require(set(row) == set(keys + fields) and key not in out, ("schema", key))
        out[key] = {k: (float(row[k]) if k in ("sae", "sse") else int(row[k])) for k in fields}
    require(set(out) == wanted, ("missing or extra keys", len(out), len(wanted)))
    return out


def horizons(route, arm):
    if route == "continuous":
        return ("-1", "0", "1", "2")
    return (arm[0] if route == "early_loss" else "H",)


def counts(x):
    return [x["missed"], x["hits"]-x["early"], x["early"]-x["two"], x["two"]]


def hours(x):
    return x["early"] + x["two"]


def changes(z):
    """Rows are the reference, columns the new model. Missing is distinct from zero."""
    matrix = [[z["n"+a+b] for b in "m012"] for a in "m012"]
    require(min(z.values()) >= 0, "negative transition")
    both = sum(matrix[i][j] for i, j in product(range(1, 4), repeat=2))
    paired = sum((j-i)*matrix[i][j] for i, j in product(range(1, 4), repeat=2))
    return dict(from_miss=sum(matrix[0][2:]), from_zero=sum(matrix[1][2:]),
                lost=sum(matrix[2][:2])+sum(matrix[3][:2]), both=both, paired=paired)


def verify(annual, transitions, metrics, historical):
    ids = [(r, a) for r, arms in ARMS.items() for a in arms]
    a = index(annual, KEY, COUNT, {(*k, u, y) for k, u, y in product(ids, RULES, YEARS)})
    p = index(transitions, PKEY, CELLS, {(*k, u, y) for k, u, y in product(PAIRS, RULES, YEARS)})
    m = index(metrics, MKEY, METRICS,
              {(r, b, j, y) for r, b in ids for j, y in product(horizons(r, b), YEARS)})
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
    for k, x in m.items():
        r, b, j, y = k
        n, ab, ss = (x[t] for t in METRICS)
        eligible = a[r, b, "cool3", y]["n_eligible"]
        require(0 < n <= eligible and isfinite(ab) and isfinite(ss) and min(ab, ss) >= 0.
                and ab**2 <= n*ss + 1e-8*max(1., n*ss), k)
        if r == "continuous":
            require(n == m["continuous", "C", "-1", y]["n"], "different error samples")
        else:
            require(n == eligible and ss <= ab + 1e-8 and ab <= n, k)
    for r, b, s, q in DUPLICATES:
        for y in YEARS:
            require(all(a[r, b, u, y] == a[s, q, u, y] for u in RULES), "duplicate annual")
            require(all(isclose(m[r, b, "H", y][f], m[s, q, "H", y][f], rel_tol=1e-11, abs_tol=1e-10)
                        for f in METRICS), "duplicate metric")
    return a, p, m, h


def compare(a, p, k, rule="cool3"):
    r, b, s, q = k
    annual = []
    total = dict.fromkeys(("from_zero", "from_miss", "lost", "both", "paired"), 0)
    for y in YEARS:
        left, ref = a[r, b, rule, y], a[s, q, rule, y]
        annual.append([left[f]-ref[f] for f in DELTA[:3]] + [hours(left)-hours(ref)])
        for label, amount in changes(p[(*k, rule, y)]).items():
            total[label] += amount
    de, dh, df, dt = map(sum, zip(*annual))
    up = [y for y, row in zip(YEARS, annual) if row[2] > 0]
    omit = [de-row[0] for row in annual]
    passed = rule == "cool3" and de > 0 and dh >= 0 and not up and min(omit) > 0
    return dict(delta=(de, dh, df, dt), swaps=total, annual=annual, false_up=up,
                omit=omit, favorable=passed)


def history(x, a, j):
    a_ok = (x["early"] >= a["early"] and x["hits"] >= a["hits"]
            and all(x[f] <= a[f] for f in ("g_false", "other_false", "raw_bad")))
    j_fa = x["false"] <= j["false"]
    j_ok = j_fa and x["early"] >= j["early"] and x["hits"] >= j["hits"]
    return dict(A_ok=a_ok, J_FA=j_fa, J_ok=j_ok, cap=x["raw"] <= 104)


def pool(m, r, b, j):
    n, ab, ss = (sum(m[r, b, j, y][f] for y in YEARS) for f in METRICS)
    if r == "continuous":
        return dict(n=n, MAE=ab/n, RMSE=sqrt(ss/n))
    return dict(n=n, Brier=ss/n)


def load(folder):
    return verify(*(read(folder/f) for f in ("r06_year.csv", "r06_pairs.csv",
                                            "r06_errors.csv", "hist_year.csv")))


def main():
    a, p, m, h = load(Path(__file__).resolve().parent/"tables")
    print("R06 development", len(a), "annual rows,", len(p), "transition rows,", len(m), "error rows")
    for r, arms in ARMS.items():
        for b in arms:
            for j in horizons(r, b):
                print(r, b, j, pool(m, r, b, j))
            for u in RULES:
                rows = [a[r, b, u, y] for y in YEARS]
                totals = {f: sum(x[f] for x in rows) for f in COUNT}
                flags = [history(x, h["A", u, y], h["J", u, y]) for x, y in zip(rows, YEARS)]
                failed = {k: [y for y, f in zip(YEARS, flags) if not f[k]] for k in flags[0]}
                print(r, b, u, totals, "hours", hours(totals), failed)
    for k in PAIRS:
        for u in RULES:
            out = compare(a, p, k, u)
            if u != "cool3":
                out.pop("favorable")
            print(k, u, out)


if __name__ == "__main__":
    main()
