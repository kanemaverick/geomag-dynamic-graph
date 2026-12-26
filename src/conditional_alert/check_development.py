"""Cross-check development-only annual tables without any hourly observations."""
from __future__ import annotations

import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

YEARS = tuple(range(2015, 2022))
NETWORKS = ("main", "subset")
VIEWS = ("dst1", "station1")
TRUE_ARMS = ("W/W", "00", "01", "10", "11")
CONTROLS = tuple((f"shift_{d}", "NA") for d in (7, 14, 21)) + tuple(
    ("noise", str(s)) for s in (17, 29, 42, 43, 73)
)
ARMS = {("real", "NA", a) for a in TRUE_ARMS} | {
    (c, s, a) for c, s in CONTROLS for a in ("N/N", "S/N")
}
CONTRASTS = {("real", "NA", a, b) for a, b in (
    ("11", "00"), ("11", "10"), ("10", "00"), ("01", "00"), ("00", "W/W"), ("11", "W/W")
)} | {(c, s, a, b) for c, s in CONTROLS for a, b in (("N/N", "00"), ("S/N", "10"))}
KEY = ("year", "mask_id", "view", "control", "seed", "arm")
COUNTS = ("n_events", "n_eligible", "n_positive_hours", "n_positive_events", "raw",
          "issued", "raw_bad", "early", "two", "hits", "missed", "false")
METRICS = ("ap", "brier_E", "brier_H", "brier_R", "coverage90")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ident(row):
    return tuple(row[k] for k in KEY)


def totals(rows, fields):
    return {f: sum(int(r[f]) for r in rows) for f in fields}


def verify_station(arms, pairs, history):
    """Keep the seven evaluation years paired. Never infer a ten-year outcome."""
    arms_by_key = {ident(a): a for a in arms}
    by_pair = {(*ident(p), p["ref"]): p for p in pairs}
    blocks = list(product(map(str, YEARS), NETWORKS, VIEWS))
    require(len(arms_by_key) == len(arms) and set(arms_by_key) ==
            {(*b, *a) for b in blocks for a in ARMS}, "incomplete arm grid")
    require(len(by_pair) == len(pairs) and set(by_pair) ==
            {(*b, *p) for b in blocks for p in CONTRASTS}, "incomplete contrast grid")
    denominators = {x["year"]: (int(x["n"]), int(x["n_eligible"])) for x in history
                    if x["rule"] == "cool3" and x["model"] == "A" and int(x["year"]) in YEARS}
    summaries = defaultdict(list)
    for k, row in arms_by_key.items():
        y, net, view, kind, seed, name = k
        require(row["status"] in ("ok", "sparse"), ("unsupported arm", k))
        n = {f: int(row[f]) for f in COUNTS}
        require(min(n.values()) >= 0 and n["hits"] + n["missed"] == n["n_events"] and
                n["hits"] + n["false"] == n["issued"] and
                n["two"] <= n["early"] <= n["hits"] <= n["issued"] <= n["raw"] <= n["n_eligible"]
                and n["raw_bad"] <= n["raw"], ("counts", k))
        require((n["n_events"], n["n_eligible"]) == denominators[y], ("denominators", k))
        require(n["n_positive_events"] <= min(n["n_events"], n["n_positive_hours"]), ("support", k))
        anchor = arms_by_key[y, "main", "dst1", "real", "NA", "W/W"]
        require(all(row[f] == anchor[f] for f in COUNTS[:4]), ("sample drift", k))
        require(all(row[f] == "NA" or 0 <= float(row[f]) <= 1 for f in METRICS) and
                isclose(float(row["issue_rate"]), n["issued"] / n["n_eligible"], abs_tol=1e-12),
                ("rates", k))
        require(row["val_c"] != "NA" and float(row["val_c"]) > 0, ("validation threshold", k))
        if view == "dst1":
            require(int(row["val_raw"]) <= 104 and int(row["val_false"]) <= 10,
                    ("validation budget", k))
        else:
            require(row["val_c"] == arms_by_key[y, net, "dst1", kind, seed, name]["val_c"],
                    ("changed cutoff", k))
        if name == "W/W":
            require(all(row[f] == anchor[f] for f in (*COUNTS, *METRICS, "val_c")), ("wind-only drift", k))
    for k, row in by_pair.items():
        y, net, view, kind, seed, a, b = k
        left = arms_by_key[k[:-1]]
        right = arms_by_key[y, net, view, "real", "NA", b]
        require(row["status"] in ("ok", "sparse"), ("unsupported pair", k))
        for f in ("early", "hits", "false"):
            require(int(row["d_" + f]) == int(left[f]) - int(right[f]), ("delta", f, k))
        for f in ("ap", "brier_E"):
            if "NA" in (left[f], right[f]):
                require(row["d_" + f] == "NA", ("unavailable metric", f, k))
            else:
                require(isclose(float(row["d_" + f]), float(left[f]) - float(right[f]), abs_tol=1e-12),
                        ("delta", f, k))
        require(int(row["gained"]) - int(row["lost"]) == int(row["d_early"]) and
                0 <= int(row["gained"]) <= int(left["early"]) and 0 <= int(row["lost"]) <= int(right["early"]),
                ("paired changes", k))
        summaries[k[1:]].append(row)
    result = {}
    for key, group in sorted(summaries.items()):
        group.sort(key=lambda r: int(r["year"]))
        delta = [int(x["d_early"]) for x in group]
        result[key] = dict(**totals(group, ("d_early", "d_hits", "d_false", "gained", "lost")),
                           min_without_one=sum(delta) - max(delta),
                           annual=delta,
                           fa_up=[int(x["year"]) for x in group if int(x["d_false"]) > 0],
                           ap_up=sum(x["d_ap"] != "NA" and float(x["d_ap"]) > 0 for x in group),
                           brier_down=sum(x["d_brier_E"] != "NA" and float(x["d_brier_E"]) < 0 for x in group))
    return result

RULES = ("cool3", "merge24_same_raw", "merge24_legacy")
VARIANTS = ("main", "noV", "noU", "cancel_only", "add_only")
SHIFTS = ("mc-", "mc+", "r-", "r+")
GRID = tuple(product((1.0, 1.25, 1.5), (.25, .5, .75)))
VOLUME = ("n_eligible", "raw", "raw_bad", "issued", "early", "two", "hits", "missed", "false",
          "g_false", "other_false")


def annual(row, a, j):
    """Reconstruct the five A tests and the J false-alarm constraint from counts."""
    failures = [f for f in ("early", "hits") if int(row[f]) < int(a[f])]
    failures += [f for f in ("g_false", "other_false", "raw_bad") if int(row[f]) > int(a[f])]
    gain = int(row["early"]) - int(a["early"])
    return dict(year=int(row["year"]), a=failures, gain=gain, cap=int(row["raw"]) > 104,
                j_fa=int(row["false"]) > int(j["false"]),
                j_hits=int(row["hits"]) - int(j["hits"]))


def verify_system(rows, history, arms):
    hist = {(int(x["year"]), x["rule"], x["model"]): x for x in history if int(x["year"]) in YEARS}
    reference = {int(x["year"]): x for x in arms if x["mask_id"] == "main" and
                 x["view"] == "dst1" and x["arm"] == "11" and x["control"] == "real"}
    grid = {(int(x["year"]), x["rule"], float(x["m"]), float(x["r"]), x["variant"], x["perturb"]): x
            for x in rows}
    keys = {(y, rule, m, r, v, "base") for y, rule, (m, r), v in product(YEARS, RULES, GRID, VARIANTS)}
    keys |= {(y, "cool3", m, r, "main", p) for y, (m, r), p in product(YEARS, GRID, SHIFTS)}
    require(len(grid) == len(rows) and set(grid) == keys, "development system grid")
    for k, row in grid.items():
        y, rule, m, r, variant, shift = k
        require(row["status"] == "ok" and row["wait_status"] in ("ok", "no_wait_support"), ("status", k))
        a, j = hist[y, rule, "A"], hist[y, rule, "J"]
        v = {f: int(row[f]) for f in VOLUME}
        require(min(v.values()) >= 0 and v["hits"] + v["missed"] == int(a["n"]) == int(row["n_events"])
                and v["false"] + v["hits"] == v["issued"] and v["g_false"] + v["other_false"] == v["false"]
                and v["raw_bad"] <= v["raw"] and v["two"] <= v["early"] <= v["hits"] <= v["issued"]
                <= v["raw"] <= v["n_eligible"] == int(a["n_eligible"]), ("system counts", k))
        if rule == "merge24_same_raw":
            base = grid[y, "cool3", m, r, variant, "base"]
            require(row["raw"] == base["raw"] and row["raw_bad"] == base["raw_bad"], ("changed raw", k))
        if rule == "cool3":
            arm = reference[y]
            require(float(arm["val_c"]) == float(row["c"]) and
                    all(int(row["val11_" + f]) == int(arm["val_" + f]) for f in ("raw", "issued", "false")),
                    ("validation cross-check", k))
            if shift == "base" and variant == "main":
                require(int(row["gained_vs_j"]) - int(row["lost_vs_j"]) == v["early"] - int(j["early"]),
                        ("event changes", k))
                require(0 <= int(row["j_lost_hits"]) <= int(row["j_blocked_hits"]) <= int(j["hits"]) and
                        0 <= int(row["j_lost_early"]) <= int(row["j_blocked_early"]) <= int(j["early"]),
                        ("cooldown attribution", k))
    summaries = []
    for m, r in GRID:
        def collect(shift):
            return [annual(grid[y, "cool3", m, r, "main", shift], hist[y, "cool3", "A"],
                           hist[y, "cool3", "J"]) for y in YEARS]
        years = collect("base")
        stable = sum(all(not a["a"] and not a["cap"] for a in collect(p)) for p in SHIFTS)
        main = [grid[y, "cool3", m, r, "main", "base"] for y in YEARS]
        no_wait = [grid[y, "cool3", m, r, "noV", "base"] for y in YEARS]
        total = totals(main, VOLUME)
        gain = [a["gain"] for a in years]
        improved = sum(g > 0 for g in gain)
        failed = {a["year"]: a["a"] for a in years if a["a"]}
        fa = [a["year"] for a in years if a["j_fa"]]
        cap = [a["year"] for a in years if a["cap"]]
        passed = (not (failed or fa or cap) and improved >= 3 and sum(gain) >= 5 and
                  sum(a["j_hits"] for a in years) >= 0 and stable >= 3)
        order = (len(failed), len(fa), -improved, -stable, max(gain) - sum(gain), -total["early"],
                 -total["hits"], total["false"], total["raw_bad"], -m, -r)
        wait = {f: total[f] - sum(int(t[f]) for t in no_wait) for f in ("early", "hits", "false")}
        summaries.append(dict(m=m, r=r, totals=total, improved=improved, d_early_a=sum(gain), stable=stable,
                              a_failed=failed, j_false=fa, cap=cap, wait=wait, passed=passed, order=order))
    summaries.sort(key=lambda z: (bool(z["cap"]), z["order"]))
    first = summaries[0] if not summaries[0]["cap"] else None
    status = "all_eliminated" if not first else "development_pass" if first["passed"] else "diagnostic_only"
    return status, summaries


def main():
    folder = Path(__file__).resolve().parent / "tables"
    hist = read(folder / "hist_year.csv")
    arms = read(folder / "dev_arms.csv")
    contrasts = read(folder / "dev_pairs.csv")
    systems = read(folder / "dev_system.csv")
    paired = verify_station(arms, contrasts, hist)
    status, summary = verify_system(systems, hist, arms)
    print("2015-2021 only.", len(arms), "arm rows,", len(contrasts), "contrasts,", len(systems), "system rows.")
    for ref in ("00", "10", "W/W"):
        print("11 vs", ref, paired["main", "dst1", "real", "NA", "11", ref])
    print("Grid decision:", status)
    for q in summary:
        print(q["m"], q["r"], "early/hits/false", *(q["totals"][f] for f in ("early", "hits", "false")),
              "A violations", q["a_failed"], "J false violations", q["j_false"],
              "cap violations", q["cap"], "perturbations passed", q["stable"])


if __name__ == "__main__":
    main()
