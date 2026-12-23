"""SPDF OMNI2 hourly, checked independently against fixed-width and whitespace layouts."""
from __future__ import annotations

import calendar
import csv
import json
import numpy as np

from sources import RAW, LOG, YEARS, sha, require

# Keys are 1-based word numbers in omni2.text and the OMNIWeb record description.
FIELDS = {"bz": (17, 999.9), "speed": (25, 9999.), "density": (24, 999.9),
          "pressure": (29, 99.99), "dst": (41, 99999), "ae": (42, 9999),
          "al": (53, 99999), "au": (54, 99999)}
WIDTHS = ([4, 4, 3, 5, 3, 3, 4, 4] + [6]*14 + [9] + [6]*6 + [9] + [6]*5
          + [7, 7, 6, 3, 4, 6, 5, 10] + [9]*5 + [3, 4, 6, 6, 6, 6, 5])
EDGES = np.cumsum([0] + WIDTHS).tolist()
SLICES = [slice(a, b) for a, b in zip(EDGES, EDGES[1:])]
require(len(WIDTHS) == 55 and EDGES[-1] == 327, "OMNI record definition")


def parse_row(row, year, idx):
    row = row.rstrip("\r\n")
    words = row.split()
    label = f"OMNI {year} line {idx+1}"
    require(len(row) == EDGES[-1] and len(words) == 55, label + " column count")
    require(all(row[s].strip() == w for s, w in zip(SLICES, words)), label + " fixed-width fields")
    require(tuple(map(int, words[:3])) == (year, idx // 24 + 1, idx % 24), label + " time mismatch")
    values = []
    for name, (col, fill) in FIELDS.items():
        value = float(words[col-1])
        require(np.isfinite(value), label + " nonfinite " + name)
        values.append(np.nan if value == fill else value)
    return values


def parse_year(path, year):
    n = (365 + calendar.isleap(year)) * 24
    with path.open(encoding="ascii") as f:
        vals = [parse_row(line, year, i) for i, line in enumerate(f)]
    require(len(vals) == n, f"OMNI {year} row count")
    data = dict(zip(FIELDS, np.asarray(vals, dtype=np.float64).T))
    info = dict(year=year, hours=n)
    for k, x in data.items():
        info[k + "_missing"] = int(np.isnan(x).sum())
        info[k + "_min"] = np.nanmin(x)
        info[k + "_max"] = np.nanmax(x)
    err = data["ae"] - (data["au"] - data["al"])
    info.update(ae_al_au_complete=np.isfinite(err).sum(),
                ae_abs_diff_gt1=(np.abs(err) > 1).sum(), ae_max_abs_diff=np.nanmax(np.abs(err)))
    return data, info


def load_omni():
    records = json.loads((LOG / "omni_sources.json").read_text())
    for r in records:
        require(sha(RAW / "omni" / r["file"]) == r["sha256"], "OMNI checksum " + r["file"])
    chunks, annual = zip(*(parse_year(RAW / "omni" / f"omni2_{y}.dat", y) for y in YEARS))
    with (LOG / "omni_yearly.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(annual[0]))
        writer.writeheader()
        writer.writerows(annual)
    return {k: np.concatenate([d[k] for d in chunks]) for k in FIELDS}


if __name__ == "__main__":
    for k, v in load_omni().items():
        print(k, len(v), "missing", np.isnan(v).sum())
