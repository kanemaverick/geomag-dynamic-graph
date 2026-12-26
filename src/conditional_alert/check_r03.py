"""Cross-check R03 annual rows. These totals do not identify individual events or missing hours."""
import csv
from itertools import product
from pathlib import Path

YEARS = tuple(range(2015, 2022))
RULES = ("cool3", "merge24_same_raw")
ARMS = {
    "response": ("raw_main", "innovation", "wind", "coverage", "raw", "pseudo"),
    "allocation": ("S_q", "S", "M", "N42_q", "W"),
    "fallback": ("guard", "plain", "wind", "coverage", "noise"),
}
TARGETS = ("early", "hits", "false")
FIELDS = ("n_events", "n_eligible", "raw", "raw_bad", "issued", "early", "two", "hits", "missed", "false")
GROUPS = ("g_false", "other_false")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def views(route):
    return ("on", "late1", "out3") if route == "fallback" else ("on",)


def grid():
    for route, arms in ARMS.items():
        yield from product((route,), arms, views(route), RULES, YEARS)


def verify(rows, history):
    base = [(int(r["year"]), (int(r["n"]), int(r["n_eligible"]))) for r in history
            if int(r["year"]) in YEARS and r["model"] == "J" and r["rule"] == "cool3"]
    ref = dict(base)
    require(set(ref) == set(YEARS) and len(base) == len(YEARS), "history calendar")
    records = {}
    for row in rows:
        key = (row["route"], row["arm"], row["view"], row["rule"], int(row["year"]))
        require(key not in records, ("repeated key", key))
        d = {f: int(row[f]) for f in FIELDS}
        a, b = (row[f] for f in GROUPS)
        if a != "NA" or b != "NA":
            require(a != "NA" and b != "NA" and min(int(a), int(b)) >= 0
                    and int(a) + int(b) == d["false"], ("false categories", key))
        require(min(d.values()) >= 0 and d["hits"] + d["missed"] == d["n_events"]
                and d["hits"] + d["false"] == d["issued"]
                and d["two"] <= d["early"] <= d["hits"] <= d["issued"]
                <= d["raw"] <= d["n_eligible"] and d["raw_bad"] <= d["raw"], ("counts", key))
        require((d["n_events"], d["n_eligible"]) == ref.get(key[-1]), ("denominators", key))
        records[key] = d
    require(set(records) == set(grid()), "missing or extra record")
    for (r, a, v, method, y), d in records.items():
        anchor = records[r, a, v, "cool3", y]
        require(all(d[f] == anchor[f] for f in ("raw", "raw_bad")), ("different raw counts", r, a, v, y))
        if r == "fallback" and a == "wind":
            require(d == records[r, a, "on", method, y], ("wind-only drift", v, method, y))
    return records


def contrast(records, r, v="on", rule="cool3", against=None):
    """The first two arms of each route are the fixed structural comparison."""
    a, b = ARMS[r][:2]
    if against is not None:
        b = against
    annual = {y: tuple(records[r, a, v, rule, y][f] - records[r, b, v, rule, y][f]
                       for f in TARGETS) for y in YEARS}
    delta = tuple(map(sum, zip(*annual.values())))
    totals = tuple(sum(records[r, a, v, rule, y][f] for y in YEARS) for f in TARGETS)
    return dict(totals=totals, delta=delta, by_year=annual,
                min_without_one=delta[0] - max(d[0] for d in annual.values()),
                false_up=[y for y, d in annual.items() if d[-1] > 0])


def main():
    directory = Path(__file__).resolve().parent / "tables"
    records = verify(read(directory / "r03_year.csv"), read(directory / "hist_year.csv"))
    print("2015-2021", len(records), "rows. Paired counts are early / hits / false.")
    for route, arms in ARMS.items():
        for view, rule in product(views(route), RULES):
            d = contrast(records, route, view, rule)
            print(route, arms[0], "vs", arms[1], view, rule, "totals", d["totals"], "delta", d["delta"],
                  "false up", d["false_up"], "minimum early delta without one year", d["min_without_one"])


if __name__ == "__main__":
    main()
