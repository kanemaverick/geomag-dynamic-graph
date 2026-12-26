"""Audit annual counts and paired gains for the R05 development experiment.

The tables cannot establish timing, score calibration or event identity.
The independent reconstruction happened before aggregation.
"""
import csv
from itertools import product
from pathlib import Path

YEARS = tuple(range(2015, 2022))
RULES = ("cool3", "merge24_same_raw")
ARMS = {
    "path_scale": ("scaled", "joint", "W", "M", "N42"),
    "year_mix": ("conservative", "joint", "W", "M", "N42"),
    "station_context": ("context", "additive", "W", "M", "N42", "joint"),
    "tail_head": ("tail", "average", "joint"),
}
KEY = ("route", "arm", "view", "rule", "year")
PKEY = ("route", "arm", "ref", "view", "rule", "year")
FIELDS = ("n_events", "n_eligible", "raw", "raw_bad", "issued", "early", "two", "hits", "missed",
          "false", "g_false", "other_false")
DELTAS = ("early", "hits", "false")
PAIRED = ("gained", "lost", "d_early", "d_hits", "d_false")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def keyed(rows, keys, fields, expected):
    out = {}
    for row in rows:
        require(set(row) == set(keys + fields), "unexpected fields")
        key = (*(row[k] for k in keys[:-1]), int(row["year"]))
        require(key not in out, ("duplicate", key))
        out[key] = {k: int(row[k]) for k in fields}
    require(set(out) == expected, "missing or extra key")
    return out


def verify(rows, pairs, history, previous):
    """The four joint arms must be numerically identical to the one published reference."""
    orig = [x for x in previous if x["route"] == "joint_path" and x["arm"] == "joint"]
    keys = set(product(("joint_path",), ("joint",), ("on",), RULES, YEARS))
    anchor = keyed(orig, KEY, FIELDS, keys)
    base = {}
    for h in history:
        y = int(h["year"])
        if y in YEARS and h["rule"] in RULES:
            k = (h["model"], h["rule"], y)
            require(k not in base, ("duplicate history", k))
            base[k] = {f: int(h["n" if f == "n_events" else f]) for f in FIELDS}
    require(set(base) == set(product(("A", "J"), RULES, YEARS)), "missing historical reference")
    grid = {(r, a, "on", rule, y) for r, arms in ARMS.items() for a, rule, y in product(arms, RULES, YEARS)}
    comparisons = {(r, arms[0], b, "on", rule, y) for r, arms in ARMS.items()
                   for b, rule, y in product(arms[1:], RULES, YEARS)}
    data = keyed(rows, KEY, FIELDS, grid)
    by_pair = keyed(pairs, PKEY, PAIRED, comparisons)
    for k, x in data.items():
        r, a, view, rule, y = k
        if a == "joint":
            require(x == anchor["joint_path", "joint", view, rule, y], ("reference changed", k))
        require(all(x[f] == base["A", "cool3", y][f] for f in ("n_events", "n_eligible")),
                ("denominator", k))
        require(min(x.values()) >= 0 and x["two"] <= x["early"] <= x["hits"] <= x["issued"]
                <= x["raw"] <= x["n_eligible"] and x["raw_bad"] <= x["raw"]
                and x["g_false"] + x["other_false"] == x["false"]
                and x["hits"] + x["false"] == x["issued"] and x["hits"] + x["missed"] == x["n_events"],
                ("inconsistent counts", k))
        require(all(x[f] == data[r, a, view, "cool3", y][f] for f in ("raw", "raw_bad")),
                ("raw trigger mismatch", k))
    for k, p in by_pair.items():
        r, a, b, view, rule, y = k
        left, right = (data[r, m, view, rule, y] for m in (a, b))
        require(all(p["d_" + f] == left[f] - right[f] for f in DELTAS), ("wrong delta", k))
        require(0 <= p["gained"] <= left["early"] and 0 <= p["lost"] <= right["early"]
                and p["gained"] - p["lost"] == p["d_early"]
                and p["gained"] + right["early"] <= left["n_events"], ("infeasible pairing", k))
    return data, by_pair, base


def compare(data, pairs, route, ref, rule="cool3"):
    """Omission is a sensitivity of yearly totals. No refit, no re-selection."""
    arm = ARMS[route][0]
    by_y = {y: pairs[route, arm, ref, "on", rule, y] for y in YEARS}
    rows = [data[route, arm, "on", rule, y] for y in YEARS]
    totals = tuple(sum(row[f] for row in rows) for f in DELTAS)
    delta = tuple(sum(p["d_" + f] for p in by_y.values()) for f in DELTAS)
    swaps = tuple(sum(p[f] for p in by_y.values()) for f in ("gained", "lost"))
    up = [y for y, p in by_y.items() if p["d_false"] > 0]
    without = {y: delta[0] - p["d_early"] for y, p in by_y.items()}
    supports = rule == "cool3" and delta[0] > 0 and delta[1] >= 0 and not up and min(without.values()) > 0
    return dict(counts=totals, difference=delta, gained_lost=swaps, false_up=up, without=without,
                favorable=supports)


def historical(data, base, route, rule="cool3"):
    """List each failure separately. Historical systems are external comparisons."""
    arm = ARMS[route][0]
    failures = {k: [] for k in ("A_ok", "J_FA", "J_ok", "cap")}
    differences = {}
    for y in YEARS:
        x = data[route, arm, "on", rule, y]
        a, j = (base[m, rule, y] for m in ("A", "J"))
        differences[y] = {m: tuple(x[k] - base[m, rule, y][k] for k in DELTAS) for m in ("A", "J")}
        a_ok = (x["early"] >= a["early"] and x["hits"] >= a["hits"]
                and all(x[f] <= a[f] for f in ("g_false", "other_false", "raw_bad")))
        j_fa = x["false"] <= j["false"]
        j_ok = j_fa and x["early"] >= j["early"] and x["hits"] >= j["hits"]
        for key, ok in zip(failures, (a_ok, j_fa, j_ok, x["raw"] <= 104)):
            if not ok:
                failures[key].append(y)
    return dict(failures=failures, differences=differences)


def main():
    folder = Path(__file__).resolve().parent / "tables"
    data, pairs, base = verify(read(folder / "r05_year.csv"), read(folder / "r05_pairs.csv"),
                               read(folder / "hist_year.csv"), read(folder / "r04_year.csv"))
    print("R05 development", len(data), "annual rows (224 distinct positions),", len(pairs), "comparisons")
    for route, arms in ARMS.items():
        primary = compare(data, pairs, route, arms[1])
        anchor = compare(data, pairs, route, "joint")
        print(route, "primary and anchor both favorable", primary["favorable"] and anchor["favorable"])
        for rule in RULES:
            for ref in arms[1:]:
                stats = compare(data, pairs, route, ref, rule)
                if rule != "cool3":
                    del stats["favorable"]
                print(route, rule, arms[0], "minus", ref, stats)
            print(route, rule, historical(data, base, route, rule))


if __name__ == "__main__":
    main()
