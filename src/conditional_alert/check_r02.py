"""Verify the R02 development grid and recover year-paired differences with the standard library."""
import csv
from itertools import product
from pathlib import Path

YEARS = tuple(range(2015, 2022))
RULES = ("cool3", "merge24_same_raw")
ARMS = {
    "innovation": ("wind", "coverage", "raw", "innovation_no_interaction", "pseudo", "innovation"),
    "windows": ("W", "M", "S", "N42"),
    "timing": ("m", "s_now", "s_pair", "s_robust", "n_pair"),
    "supplement": ("A", "J", "net", "fixed", "mean_change"),
}
KEY = ("route", "arm", "view", "rule", "year")
FIELDS = ("n_events", "n_eligible", "raw", "raw_bad", "issued", "early", "two", "hits", "missed",
          "false", "g_false", "other_false")
TARGETS = ("early", "hits", "false")
PAIRS = (
    ("innovation", "innovation", "coverage"), ("innovation", "innovation", "raw"),
    ("innovation", "innovation", "innovation_no_interaction"), ("innovation", "innovation", "pseudo"),
    ("windows", "S", "M"), ("windows", "S", "N42"),
    ("timing", "s_robust", "s_now"), ("timing", "s_robust", "s_pair"),
    ("timing", "s_robust", "m"), ("timing", "s_robust", "n_pair"),
    ("supplement", "net", "J"), ("supplement", "net", "fixed"),
    ("supplement", "net", "mean_change"),
)


def views(route):
    return ("on", "late1", "out3") if route == "timing" else ("on",)


def grid():
    for route, models in ARMS.items():
        yield from product((route,), models, views(route), RULES, YEARS)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(rows, history):
    base = {}
    for h in history:
        y = int(h["year"])
        if y in YEARS and h["rule"] in RULES:
            k = (h["model"], h["rule"], y)
            require(k not in base, ("duplicate historical key", k))
            base[k] = {f: int(h["n" if f == "n_events" else f]) for f in FIELDS}
    require(set(base) == set(product(("A", "J"), RULES, YEARS)), "missing historical reference")
    out = {}
    for row in rows:
        require(set(row) == set(KEY + FIELDS), "unexpected fields")
        key = (*(row[k] for k in KEY[:-1]), int(row["year"]))
        require(key not in out, ("duplicate key", key))
        out[key] = {k: int(row[k]) for k in FIELDS}
    require(set(out) == set(grid()), "missing or extra R02 key")
    for key, x in out.items():
        route, arm, view, rule, y = key
        a = base["A", "cool3", y]
        require(all(x[k] == a[k] for k in ("n_events", "n_eligible")), ("different denominator", key))
        require(min(x.values()) >= 0 and x["two"] <= x["early"] <= x["hits"] <= x["issued"]
                <= x["raw"] <= x["n_eligible"] and x["raw_bad"] <= x["raw"]
                and x["g_false"] + x["other_false"] == x["false"]
                and x["hits"] + x["false"] == x["issued"]
                and x["hits"] + x["missed"] == x["n_events"], ("inconsistent counts", key))
        if route == "supplement" and arm in ("A", "J"):
            require(x == base[arm, rule, y], ("history mismatch", key))
        raw = out[route, arm, view, "cool3", y]
        require(all(raw[f] == x[f] for f in ("raw", "raw_bad")), ("different raw counts", key))
    return out


def contrast(data, route, left, right, view="on", rule="cool3"):
    """No refitting when omitting a year. This is a sensitivity of totals only."""
    a, b = ([data[route, arm, view, rule, y] for y in YEARS] for arm in (left, right))
    by_year = {y: tuple(u[k] - v[k] for k in TARGETS) for y, u, v in zip(YEARS, a, b)}
    totals = tuple(sum(t[k] for t in a) for k in TARGETS)
    delta = tuple(map(sum, zip(*by_year.values())))
    return dict(totals=totals, delta=delta, by_year=by_year,
                false_up=[y for y, d in by_year.items() if d[2] > 0],
                min_without_one=delta[0] - max(d[0] for d in by_year.values()))


def main():
    folder = Path(__file__).resolve().parent / "tables"
    data = verify(read(folder / "r02_year.csv"), read(folder / "hist_year.csv"))
    a = [data["supplement", "A", "on", "cool3", y] for y in YEARS]
    print("2015-2021", len(data), "rows.", sum(x["n_events"] for x in a), "events.",
          sum(x["n_eligible"] for x in a), "eligible hours. Counts are early / hits / false.")
    for route, left, right in PAIRS:
        for view, rule in product(views(route), RULES):
            s = contrast(data, route, left, right, view, rule)
            print(route, left, "vs", right, view, rule, "totals", s["totals"], "delta", s["delta"],
                  "false up", s["false_up"], "min early delta without one year", s["min_without_one"])


if __name__ == "__main__":
    main()
