"""Offline build and data self-check. Python 3.9+ standard library only."""
import argparse
import csv
import hashlib
from datetime import datetime, timedelta
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def check(ok, what):
    if not ok:
        raise ValueError(what)


def source():
    audit = json.loads((HERE/"audit.json").read_text(encoding="utf-8"))
    raw = (HERE/"data.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == audit["derived_sha256"], "payload hash")
    data = json.loads(raw)
    frames, models, sites = data["frames"], data["models"], data["sites"]
    check(len(frames) == 144 and len(models) == 9 and len(sites) == 43, "shape")
    check(set(data) == {"frames", "models", "sites", "land"}, "unexpected fields")
    check(all(set(s) == {"code","lat","lon"} and -90 <= s["lat"] <= 90 and -180 <= s["lon"] <= 180
              for s in sites), "station metadata")
    with (HERE/"hourly_check.csv").open(encoding="utf-8", newline="") as f:
        hourly = list(csv.DictReader(f))
    check(len(hourly) == 144, "reference count")
    splits = 0
    for k,(frame,truth) in enumerate(zip(frames,hourly)):
        check(set(frame) == {"end","active","edges","pairs","dst"}, "unexpected frame fields")
        valid = set(frame["active"])
        edges = set(map(tuple,frame["edges"]))
        require_end = (datetime(2024,5,9,1)+timedelta(hours=k)).strftime("%Y-%m-%dT%HZ")
        check(frame["end"] == truth["verify_end_utc"] == require_end and frame["dst"] == float(truth["dst"]),
              f"verification clock {k}")
        check(len(valid) == len(frame["active"]) == int(truth["n_active"]) and
              len(edges) == len(frame["edges"]) == int(truth["n_edges"]) and
              frame["pairs"] == int(truth["n_possible_edges"]) and
              len(edges)/frame["pairs"] == float(truth["edge_density"]), f"network totals {k}")
        for a,b in edges:
            check(0 <= a < b < len(sites) and a in valid and b in valid, f"bad edge {k}")
            splits += abs(sites[a]["lon"]-sites[b]["lon"]) > 180
    check(splits == 2366, "wrap count")
    check(all(len(obj["pred"]) == 3 and all(len(seq) == 144 for seq in obj["pred"])
              for obj in models.values()), "forecast count")
    p = models["gnn_dynamic_obs"]["pred"]
    check([frames[k]["dst"] for k in [41,42,43,50]] == [66,-33,-131,-406], "key hours")
    check([v.index(min(v)) for v in p] == [50,51,53] and
          [round(min(v),1) for v in p] == [-412.2,-403.6,-385.7], "minima")
    check([round(v[50]+406,1) for v in p] == [-6.2,94.3,133.8], "errors")
    check([round(v[43],1) for v in p] == [-76.2,42.6,19.0], "release/verification alignment")
    html = (HERE/"page.html").read_text(encoding="utf-8")
    for key, value in (("CSS",(HERE/"style.css").read_text(encoding="utf-8")),
                       ("DATA",raw.decode("utf-8")),("JS",(HERE/"replay.js").read_text(encoding="utf-8"))):
        check("</script" not in value.lower(), "unescaped script")
        html = html.replace("/*"+key+"*/",value)
    check(not re.search(r"(?:src|href)=|@import|url\(|fetch\(|XMLHttpRequest|/(?:Users|home)/|file:",html,re.I),
          "unexpected external or local reference")
    print(f"PASS 144 UTC frames, 9 models, 3 leads, {splits} wrapped edges, source and case checks")
    return html.encode("utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=HERE/"storm.html")
    ap.add_argument("--check", action="store_true", help="compare existing HTML without writing")
    args = ap.parse_args()
    payload = source()
    if args.check:
        check(args.output.read_bytes() == payload, "HTML differs")
    else:
        args.output.write_bytes(payload)
    print("storm.html", len(payload), "bytes SHA-256", hashlib.sha256(payload).hexdigest())
