#!/usr/bin/env python3
"""Offline cross-file AE and 2022 station coverage audit. Standard library only."""
import calendar
import csv
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit,parse_qs

ROOT=Path(__file__).resolve().parents[1]


def need(test,why):
    if not test:
        raise ValueError(why)


def js(p):
    return json.loads((ROOT/p).read_bytes())


def table(p):
    with (ROOT/p).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def by_year(name):
    rows=table(name)
    d={int(r["year"]):r for r in rows}
    need(len(d)==len(rows)==12 and set(d)==set(range(1997,2009)),name)
    return d


def check_ae():
    src="basdata/omni_sources.json"
    frozen=js("aecheck/aecheck/frozen.json")
    need(sha256((ROOT/src).read_bytes()).hexdigest()==frozen["source_manifest_sha256"],"OMNI list hash")
    inputs={r["file"]:r for r in js(src)}
    docs={r["file"]:r for r in js("aecheck/nasa_documents.json")}
    need(inputs["omni2.text"]==docs["omni2.text"],"OMNI fields reference")
    polar=js("basdata/interface.json")["sha256"]
    info=js("aecheck/audit.json")
    need(frozen["polar_sha256"]==polar==info["polar_sha256"],"training input digest")
    meta=info["hapi_info"]["min_ae"]
    need(meta["cadence"]=="PT1M" and meta["timeStampLocation"]=="center" and
         "1=provisional" in meta["versionCode"]["description"],"Kyoto metadata")
    for key in ("ae","dst"):
        need(js(f"polar/outputs/{key}_config.json")["input_sha256"]==polar,"polar input "+key)
    frozen_files={i["file"]:i for i in frozen["files"]}
    certified={r["name"]:r for n in ("kyoto","version") for r in js("aecheck/"+n+"_sources.json")}
    annual=by_year("basdata/omni_yearly.csv")
    units=by_year("aecheck/version_counts.csv")
    rounding=by_year("aecheck/rounding.csv")
    editions={(int(r["year"]),r["index"]):r for r in table("aecheck/edition_counts.csv")}
    count=delta=0
    for year,r in annual.items():
        n=24*(365+calendar.isleap(year))
        file=f"omni2_{year}.dat"
        need(frozen_files[file]==inputs[file] and inputs[file]["bytes"]==328*n,file)
        for what,suffix,fmt,mult in (("kyoto","wdc","wdc",4*401),("codes","csv","csv",25*60)):
            source=certified[f"{what}_{year}.{suffix}"]
            u=urlsplit(source["url"])
            q=parse_qs(u.query)
            expected={"id":["min_ae"],"time.min":[f"{year}-01-01T00:00:00Z"],
                      "time.max":[f"{year+1}-01-01T00:00:00Z"],"format":[fmt]}
            if what=="codes":
                expected["parameters"]=["Time,versionCode"]
            need(u.hostname=="wdc.kugi.kyoto-u.ac.jp" and u.path=="/hapi/data" and q==expected and
                 source["bytes"]==mult*n and source["response"].startswith("200 "),what+" calendar")
        v=units[year]
        code=int(v["versionCode"])
        need(divmod(code,10)==(int(v["processing_level"]),int(v["generation"]))==(1,0)
             and int(v["minutes"])==60*n,"provisional")
        for name in ("AE","AL","AU","AO"):
            a=editions[year,name]
            need(a["edition"]=="PRVAE/E02" and int(a["hours"])==n,"WDC status")
        d=rounding[year]
        need(n==int(r["hours"])==int(r["ae_al_au_complete"])==int(d["hours"]),"year coverage")
        need(int(r["ae_abs_diff_gt1"])==int(d["hourly_abs_gt_1"])==0 and
             float(r["ae_max_abs_diff"])==float(d["hourly_max_abs_nT"])==1,"hourly identity")
        diffs=int(d["hourly_delta_p1"])+int(d["hourly_delta_m1"])
        need(diffs==int(d["hourly_ae_differs_from_difference_of_hourly_values"]),"order of rounding")
        count+=n
        delta+=diffs
    for r in table("aecheck/alignment.csv"):
        if r["index"]=="AE" and r["period"]=="test_2006_2008":
            lag=int(r["kyoto_offset_h"])
            n=int(r["compared"])
            need(n==sum(int(annual[y]["hours"]) for y in (2006,2007,2008))-abs(lag),"lag support")
            print("AE Kyoto offset h",lag,"compared",n,"equal",r["exact"],"MAE nT",r["mae_nT"])
    print("PASS basdata/omni_sources,interface,omni_yearly -> aecheck/frozen,version,edition,rounding -> polar configs")
    print("PRVAE/E02, code 10",count*60,"minutes,",count,"hours,",delta,"hourly AE vs rounded AU-AL differences")


def stations():
    a=table("substorm/metadata/data_quality_summary.csv")
    precise=[]
    rounded=[]
    for r in a:
        n=int(r["raw_rows"])
        good=int(r["valid_minutes"])
        need(n==525600==good+int(r["missing_minutes"]) and int(r["duplicate_timestamps"])==0,"2022 support")
        need(abs(100*good/n-float(r["completeness_pct"]))<.000051,"station coverage")
        if good*100>=98*n:
            precise.append(r["obs_code"])
        if round(100*good/n,1)>=98:
            rounded.append(r["obs_code"])
    need(len(a)==24 and set(rounded)-set(precise)=={"BOU"},"2022 boundary")
    print("PASS substorm/metadata/data_quality_summary.csv, >=98% raw vs 1-decimal",len(precise),len(rounded))


if __name__=="__main__":
    check_ae()
    stations()
