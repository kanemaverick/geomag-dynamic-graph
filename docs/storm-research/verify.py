"""Recompute the three stage tables from published aggregates, offline."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
CX = SRC / "conditional_alert" / "tables"
DECADE = list(range(2015, 2025))
DEV = DECADE[:7]
NORMAL = "仅 Dst 晚 1 小时"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def where(data, **criteria):
    return [x for x in data if all(x[k] == v for k, v in criteria.items())]


def years(data, span=DECADE):
    part = sorted((x for x in data if int(x["year"]) in span), key=lambda x: int(x["year"]))
    need([int(x["year"]) for x in part] == span, "Missing or duplicate year")
    return part


def total(data, key):
    return sum(int(x[key]) for x in data)


def counts(data):
    return tuple(total(data, k) for k in ("early", "hits", "false"))


def compare(file, calculated):
    stored = table(HERE / file)
    need(len(stored) == len(calculated), file + " length")
    for line, (x, y) in enumerate(zip(stored, calculated), 2):
        need(list(x.values()) == [str(v) for v in y], f"{file} line {line}")
    print(f"{file}  {len(stored)} rows OK")


def files():
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    project = HERE.parents[1].resolve()
    for name, digest in manifest["sha256_lf"].items():
        source = (project / name).resolve()
        need(source.is_relative_to(project), name)
        data = source.read_bytes().replace(b"\r\n", b"\n")
        need(hashlib.sha256(data).hexdigest() == digest, name)
    print("Source and report fingerprints OK:", len(manifest["sha256_lf"]))


def trial():
    def read_json(name):
        return json.loads((HERE / "pilot" / name).read_text(encoding="utf-8-sig"))

    t, r = read_json("trial.json"), read_json("replay.json")
    need(t["n_val"] == t["n_train"] == r["n"] == 8698 and t["n_test"] == 0, "Trial split")
    for name, result in t["models"].items():
        need(result["epochs"] == 1 and r[name]["replay_max_abs_diff"] == 0, name)
        need(result["rmse_h1_h2_h3"] == r[name]["rmse"], name)
        need(math.isclose(mean(r[name]["rmse"]), r[name]["mean"], abs_tol=1e-8), name)
    need(read_json("selection.json")["n"] == 4282, "First half")
    corrected = read_json("correction.json")
    need(corrected["n"] == 4354 and corrected["k"] == [1.75, 1.5, 1.25], "Second half")
    met = corrected["metrics"]
    for k in ("static", "candidate"):
        z = met[k]
        need(z["n_events"] == 12 and z["early"] == 0 and z["false_alarms"] == 3, k)
    need([met[k]["hits"] for k in ("static", "candidate")] == [0, 2], "Pilot hits")
    gain = 100 * (1 - mean(met["candidate"]["h"]) / mean(met["static"]["h"]))
    need(round(gain, 2) == 0.72, "Pilot gain")


def decade():
    annual = table(SRC / "autonomous_alert/tables/warnings.csv")
    comparison = []
    baseline = {}
    for case, title in [("dst1", NORMAL), ("dst2", "仅 Dst 晚 2 小时")]:
        for model, tag in [("asof", "异步 A"), ("proposal", "保留方案 J")]:
            group = years(where(annual, rule="cool3", case=case, model=model))
            need(total(group, "n") == 178, case)
            baseline[case, model] = group
            for row in group:
                comparison.append([title, tag] + [row[k] for k in ("year", "n", "early", "two", "hits", "false")])
    compare("annual.csv", comparison)
    for case, pair in [("dst1", ((46, 99, 108), (51, 103, 96))),
                       ("dst2", ((34, 78, 119), (47, 93, 81)))]:
        a, j = (baseline[case, k] for k in ("asof", "proposal"))
        need((counts(a), counts(j)) == pair, case)
        if case == "dst2":
            need(all(int(b["false"]) <= int(x["false"]) for x, b in zip(a, j)), "Annual false alarms")
            need(sum(int(b["early"]) > int(x["early"]) for x, b in zip(a, j)) == 6, "Early wins")
            need(all(int(b["early"]) >= int(x["early"]) for x, b in zip(a, j)), "Early losses")
    return baseline["dst1", "proposal"]


def structure(j):
    folders = [".", "phase", "delayed", "pulse", "temporal", "offset", "vector",
               "common", "basis", "seed", "split", "snapshots", "low_rank", "excursion",
               "agreement", "coupling", "polarity", "compression", "exposure", "innovation",
               "smoothing", "hazards", "stages", "conditional", "ranking"]
    path = SRC / "station_structure"
    progress = (path / "PROGRESS.md").read_text(encoding="utf-8-sig")
    lines = [s for s in progress.splitlines() if s.startswith("| [")]
    need(len(lines) == len(folders) == 25, "Structure batches")
    result = []
    for i, (name, line) in enumerate(zip(folders, lines), 1):
        info = [s.strip().strip(chr(96)) for s in line.strip("|").split("|")]
        title = info[0].split("　", 1)[1].split("]")[0]
        rows = where(table(path / "tables" / name / "annual.csv"), model=info[1])
        cool = years(where(rows, rule="cool3"))
        merged = years(where(rows, rule="merge24"))
        up = sum(int(a["false"]) > int(b["false"]) for a, b in zip(cool, j))
        need(up >= 2 and total(cool, "n") == total(merged, "n") == 178, name)
        dev, late, ten, m = ["/".join(map(str, counts(x))) for x in (cool[:7], cool[7:], cool, merged)]
        need([dev, late, ten, str(up), m] == info[2:], name)
        result.append([i, title, info[1], dev, late, *counts(cool), up, m])
    compare("structure.csv", result)


def codex(j):
    hist = years(where(table(CX / "hist_year.csv"), model="J", rule="cool3"), DEV)
    need([counts([r]) for r in hist] == [counts([r]) for r in j[:7]], "J in both studies")
    labels = {"dst1": NORMAL, "on": NORMAL, "station1": "台站再晚 1 小时",
              "late1": "台站再晚 1 小时", "out3": "台站最近 3 小时缺失"}
    out = []

    def entry(n, route, key, view, items):
        d = years(items, DEV)
        need(sum(int(a.get("n_events", a.get("n"))) for a in d) == 107, f"{n} {route} {key}")
        e, h, f = counts(d)
        delta = [""] * 5
        if labels[view] == NORMAL:
            up = [a["year"] for a, b in zip(d, hist) if int(a["false"]) > int(b["false"])]
            de, dh, df = [x - y for x, y in zip(counts(d), counts(hist))]
            leave = min(de - int(a["early"]) + int(b["early"]) for a, b in zip(d, hist))
            delta = [de, dh, df, "、".join(up) or "无", leave]
        out.append([n, route, key, labels[view], e, h, f, total(d, "two"), 107-h, *delta])

    entry(0, "HIST", "J", "on", hist)
    arms = table(CX / "dev_arms.csv")
    for view in ("dst1", "station1"):
        for arm in ("W/W", "00", "10", "01", "11"):
            part = where(arms, view=view, mask_id="main", control="real", arm=arm)
            entry(1, "两阶段", arm, view, part)
    systems = where(table(CX / "dev_system.csv"), rule="cool3", variant="main", perturb="base")
    for m in ("1.0", "1.25", "1.5"):
        for r in ("0.25", "0.5", "0.75"):
            entry(1, "联合发报", f"m{m} r{r}", "on", where(systems, m=m, r=r))
    for n in range(2, 12):
        groups = defaultdict(list)
        for a in where(table(CX / f"r{n:02d}_year.csv"), rule="cool3"):
            groups[a["route"], a["arm"], a.get("view", "on")].append(a)
        for (route, key, view), g in groups.items():
            entry(n, route, key, view, g)
    compare("codex.csv", out)
    comparable = [x for x in out if x[3] == NORMAL]
    need(len(comparable) == 210 and len(out) == 235, "Clock")
    passing = [x for x in comparable if x[9] > 0 and x[10] >= 0 and x[12] == "无" and x[13] > 0]
    need(not passing, "Retrospective check")
    pair = years(where(table(CX / "r11_pairs.csv"), route="timing", arm="M", ref="F", rule="cool3"), DEV)
    categories = ["12", "0", "m"]
    matrix = [[sum(total(pair, "n" + u + v) for u in i for v in k) for k in categories] for i in categories]
    need(matrix == [[30, 4, 3], [1, 30, 1], [1, 6, 31]], "R11 F to M")


def errors():
    x = table(SRC / "uncertain_alert/tables/intervals.csv")
    for case, expected in (("dst1", 25.5), ("dst2", 13.4), ("chain1", 0.1)):
        a, b = [years(where(x, case=case, group="all", arm=arm)) for arm in ("wind", "station")]
        need(total(a, "n") == total(b, "n"), case)
        def mae(data):
            return sum(float(r["abs_error"]) for r in data) / total(data, "n")
        need(round(100 * (1 - mae(b) / mae(a)), 1) == expected, case)
    x = table(CX / "r06_errors.csv")
    for h, expected in enumerate((25.6, 11.8, 3.9, 1.6), start=-1):
        rmse = []
        for arm in ("C", "S"):
            d = years(where(x, route="continuous", arm=arm, horizon=str(h)), DEV)
            need(total(d, "n") == 56435, arm)
            rmse.append(math.sqrt(sum(float(r["sse"]) for r in d) / 56435))
        need(round(100 * (1 - rmse[1] / rmse[0]), 1) == expected, f"R06 h={h}")


if __name__ == "__main__":
    files()
    trial()
    reference = decade()
    structure(reference)
    codex(reference)
    errors()
    print("OK: pilot, 300 summary rows, two delay scenarios, station errors and R11 transitions.")
