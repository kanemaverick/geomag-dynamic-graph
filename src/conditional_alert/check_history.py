"""Verify published counts and paired intervals, without reconstructing event matches."""
from pathlib import Path
import csv
import numpy as np


TABLES = Path(__file__).resolve().parent / "tables"
MODELS = ("A", "J")
RULES = ("cool3", "merge24_same_raw", "merge24_legacy")
PERIODS = {"dev": range(2015, 2022), "seen": range(2022, 2025), "all": range(2015, 2025)}
FIELDS = ("n", "hours", "n_eligible", "raw", "raw_bad", "issued", "early", "two",
          "hits", "missed", "false", "g_false", "other_false")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load(key, values):
    with (TABLES / f"hist_{key}.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == [key, "rule", "model", *FIELDS], "column mismatch")
        out = {}
        for row in reader:
            k = (row[key], row["rule"], row["model"])
            require(k not in out, f"duplicate row {k}")
            a = {field: int(row[field]) for field in FIELDS}
            require(min(a.values()) >= 0 and a["hits"] + a["missed"] == a["n"], k)
            require(a["two"] <= a["early"] <= a["hits"] <= a["issued"], k)
            require(a["issued"] <= a["raw"] <= a["n_eligible"] <= a["hours"], k)
            require(a["raw_bad"] <= a["raw"] and a["hits"] + a["false"] == a["issued"], k)
            require(a["false"] == a["g_false"] + a["other_false"], k)
            out[k] = a
    expected = {(str(y), rule, name) for y in values for rule in RULES for name in MODELS}
    require(out.keys() == expected, "missing or extra keys")
    return out


def main():
    annual = load("year", PERIODS["all"])
    totals = load("period", PERIODS)
    for (period, rule, name), row in totals.items():
        subset = [annual[str(y), rule, name] for y in PERIODS[period]]
        for k in FIELDS:
            require(row[k] == sum(v[k] for v in subset), (period, rule, name, k))
    print(f"{len(annual)} annual rows, {len(totals)} period rows, {len(FIELDS)*len(totals)} sums OK")
    metrics = ("early", "hits", "false")
    delta = np.array([[annual[str(y), "cool3", "J"][k] - annual[str(y), "cool3", "A"][k]
                       for k in metrics] for y in PERIODS["all"]])
    draws = np.random.default_rng(42).integers(len(delta), size=(5000, len(delta)))
    lo, hi = np.quantile(delta[draws].sum(axis=1), [.025, .975], axis=0)
    for name, value, low, high in zip(metrics, delta.sum(axis=0), lo, hi):
        print(f"J - A, {name}: {value:+d}, 95% paired-year quantiles [{low:g}, {high:g}]")


if __name__ == "__main__":
    main()
