"""Offline audit of this snapshot's summary tables. Does not access online services.
Usage: python aecheck/verify_tables.py .    (from the evidence root)
"""
import argparse
import calendar
import csv
import json
import re
from pathlib import Path

YEARS=range(1997,2009)
FIELDS=("AE","AL","AU")
PARTS={"all_1997_2008":YEARS,"train_1997_2004":range(1997,2005),
       "validation_2005":(2005,),"test_2006_2008":range(2006,2009)}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify(base):
    def read(name):
        return json.loads((base/name).read_text())

    def rows(name, *cols):
        data={}
        with (base/(name+".csv")).open(newline="") as f:
            for row in csv.DictReader(f):
                key=tuple(row[c] for c in cols)
                check(key not in data, f"duplicate {name} {key}")
                data[key]=row
        return data

    monthly,annual,periods=[rows(name,"period","index") for name in ("monthly","yearly","comparison")]
    editions=rows("edition_counts","year","index")
    versions=rows("version_counts","year")
    scalar=rows("scalar","year")
    diag=rows("rounding","year")
    lag=rows("alignment","period","index","kyoto_offset_h")
    check([len(d) for d in (monthly,annual,periods,editions,versions,scalar,diag,lag)]==
          [432,36,12,48,12,12,12,36],"table size")
    for row in (*monthly.values(),*annual.values(),*periods.values()):
        check(row["exact"]==row["compared"]==row["hours"],"exact vs expected hours")
        for key in ("omni_missing","kyoto_hour_missing","kyoto_minute_missing","hours_lt60","hours_empty",
                    "unequal","omni_minus_kyoto_p1","omni_minus_kyoto_m1","abs_gt_1","max_abs_nT",
                    "mae_nT","mean_signed_nT","rmse_nT","recalc_missing_mismatch","recalc_hour_diff",
                    "half_ties_mismatched","abs_gt1_vs_unrounded"):
            check(float(row[key])==0,f"snapshot mismatch {row['period']} {row['index']} {key}")
        check(float(row["max_abs_vs_unrounded_nT"])<=0.5,"rounding residual")
    for year in YEARS:
        y=str(year)
        n=24*(365+calendar.isleap(year))
        for k in FIELDS:
            months=[monthly[f"{y}-{m:02d}",k] for m in range(1,13)]
            for m,row in enumerate(months,1):
                check(int(row["hours"])==24*calendar.monthrange(year,m)[1],"calendar month")
            for key in ("hours","half_ties","differs_from_even"):
                check(sum(int(row[key]) for row in months)==int(annual[y,k][key]),key)
        for k in (*FIELDS,"AO"):
            ed=editions[y,k]
            check(ed["edition"]=="PRVAE/E02" and int(ed["hours"])==n,"WDC editions")
        v=versions[y,]
        check(int(v["minutes"])==60*n and v["versionCode"]=="10" and
              v["processing_level"]=="1" and v["generation"]=="0","HAPI version")
        s=scalar[y,]
        check(s["hours"]==s["complete_triplets"]==str(n) and
              all(int(value)==0 for key,value in s.items() if key.startswith("different_")),"scalar")
        check(s["nasa_series_sha256"]==s["published_series_sha256"]==s["reduced_series_sha256"]
              and re.fullmatch("[a-f0-9]{64}",s["nasa_series_sha256"]),"annual canonical digests")
        d=diag[y,]
        check(int(d["minutes"])==60*n and int(d["hours"])==n
              and int(d["minute_ae_differs_from_au_minus_al"])==0
              and int(d["hourly_ae_differs_from_rounded_mean_of_minute_differences"])==0
              and int(d["hourly_abs_gt_1"])==0 and int(d["hourly_max_abs_nT"])==1
              and int(d["hourly_delta_p1"])+int(d["hourly_delta_m1"])==
              int(d["hourly_ae_differs_from_difference_of_hourly_values"]),"AU/AL identity")
    for name,years in PARTS.items():
        for k in FIELDS:
            agg=periods[name,k]
            for key in ("hours","half_ties","differs_from_even"):
                check(sum(int(annual[str(y),k][key]) for y in years)==int(agg[key]),key)
            for offset in (-1,0,1):
                r=lag[name,k,str(offset)]
                check(int(r["compared"])==int(agg["hours"])-abs(offset),"shift lengths")
                check((int(r["abs_gt_1"])==0)==(offset==0),"control offset")
        ae=periods[name,"AE"]
        diagnostic=sum(int(diag[str(y),]["hourly_ae_differs_from_difference_of_hourly_values"]) for y in years)
        print(name,"AE matched",ae["exact"],"ties",ae["half_ties"],
              "ties-to-even discrepancies",ae["differs_from_even"],"hourly AU-AL discrepancies",diagnostic)
    frozen=json.loads(Path(__file__).with_name("frozen.json").read_text())
    audit=read("audit.json")
    check(frozen["polar_sha256"]==audit["polar_sha256"] and audit["npz_matches_omni"],"frozen NPZ")
    sources,vcodes=read("kyoto_sources.json"),read("version_sources.json")
    check(len(frozen["files"])==len(vcodes)==12 and len(sources)==15,"source manifests")
    for item in [*frozen["files"],*sources,*vcodes]:
        check(re.fullmatch("[a-f0-9]{64}",item["sha256"]) and item["bytes"]>0,"SHA format")
    for year in YEARS:
        nh=24*(365+calendar.isleap(year))
        for manifest,name,size in ((sources,f"kyoto_{year}.wdc",4*401*nh),
                                    (vcodes,f"codes_{year}.csv",60*25*nh)):
            item=next(r for r in manifest if r["name"]==name)
            check(item["bytes"]==size and "/data?id=min_ae&" in item["url"],"response bytes or dataset")
    print("PASS 144 calendar months, 12 years, four periods, three indices and annual AE hashes.")


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("directory",type=Path)
    verify(arg.parse_args().directory)
