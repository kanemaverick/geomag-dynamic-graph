"""Optional metadata-only lookup, never used in ranking or NPZ files."""
from __future__ import annotations

import csv
import json
from sources import curl, RAW, LOG, save_report, manifest

URL = "https://wdcapi.bgs.ac.uk/metadata/observatory-metadata?historical_instruments=false"
DATE = "2001-01-01T00:00:00"


def main():
    dest = RAW / "observatory_metadata.json"
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        curl(URL, tmp)
        tmp.replace(dest)
    info = json.loads(dest.read_text(encoding="utf8"))["data"]
    with (LOG/"station_coverage.csv").open(encoding="utf8") as src:
        codes = [row["code"] for row in csv.DictReader(src) if row["rank"]]
    result = []
    for code in codes:
        matches = [(s["attributes"]["name"], loc) for s in info if code == s["observatory_iaga_code"]
                   for loc in s["locations"] if loc["valid_from"] and loc["valid_from"] <= DATE
                   and (loc["valid_to"] or "9999") > DATE and float(loc["latitude"]) > 0]
        if len(matches) != 1:
            continue
        name, loc = matches[0]
        result.append(dict(code=code, candidate_name=name, date=DATE[:10],
                           latitude_deg=float(loc["latitude"]), longitude_deg=float(loc["longitude"]),
                           datum=loc["geodetic_datum"]))
    with (LOG/"geographic_candidates.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    save_report("geographic_metadata_source.json", manifest(dest, URL))
    print("Historical observatory metadata candidates", len(result), "of", len(codes))


if __name__ == "__main__":
    main()
