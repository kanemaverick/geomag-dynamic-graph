"""Separate standard-library pass over AE. Join by UTC time, not row order.
Emit only aggregate counts and SHA-256 of the full annual series.
"""
import csv
import hashlib
from datetime import datetime,timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE=Path("aecheck")
OUT=HERE/"audit"


def fail_if(condition, message):
    if condition:
        raise ValueError(message)


def reduce_ae(numbers):
    observed=[x for x in numbers if x!=99999]
    if not observed:
        return None
    return int((Decimal(sum(observed))/len(observed)).quantize(Decimal(1),rounding=ROUND_HALF_UP))


def digest(series):
    h=hashlib.sha256()
    for t,val in sorted(series.items()):
        v="NA" if val is None else str(val)
        h.update(f"{t:%Y%m%d%H},{v}\n".encode("ascii"))
    return h.hexdigest()


def independent(year):
    origin=datetime(year,1,1)
    hours=(datetime(year+1,1,1)-origin).days*24
    nasa={}
    byminute={}
    published={}
    with Path(f"raw/omni/omni2_{year}.dat").open() as f:
        for line in f:
            row=line.split()
            yr,doy,hr=map(int,row[:3])
            ts=datetime(yr,1,1)+timedelta(days=doy-1,hours=hr)
            fail_if(yr!=year or not 0<=hr<24 or ts in nasa,"unexpected NASA timestamp")
            nasa[ts]=None if row[41]=="9999" else int(row[41])
    with (HERE/"best"/f"kyoto_{year}.wdc").open(encoding="ascii") as f:
        for row in f:
            if row[18]!="E":
                continue
            fail_if(row[21:24]!="AE " or row[24:34].strip()!="PRVAE/E02","unexpected AE record")
            stamp=str(year//100)+row[12:18]+row[19:21]
            ts=datetime.strptime(stamp,"%Y%m%d%H")
            fail_if(ts in published or ts.year!=year,"unexpected WDC timestamp")
            nums=list(map(int,row[34:].split()))
            fail_if(len(nums)!=61,"unexpected minutes count")
            published[ts]=None if nums[60]==99999 else nums[60]
            byminute[ts]=reduce_ae(nums[:60])
    required={origin+timedelta(hours=i) for i in range(hours)}
    fail_if(required!=set(nasa) or required!=set(published),"incomplete hourly axes")
    return dict(year=year,hours=hours,
                complete_triplets=sum(all(s[t] is not None for s in (nasa,published,byminute)) for t in required),
                different_nasa_published=sum(nasa[t]!=published[t] for t in required),
                different_nasa_reduced=sum(nasa[t]!=byminute[t] for t in required),
                different_published_reduced=sum(published[t]!=byminute[t] for t in required),
                nasa_series_sha256=digest(nasa),published_series_sha256=digest(published),
                reduced_series_sha256=digest(byminute))


def main():
    summaries=[independent(y) for y in range(1997,2009)]
    with (OUT/"scalar.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    fields=("hours","complete_triplets","different_nasa_published","different_nasa_reduced",
            "different_published_reduced")
    print("Independent AE totals", {k:sum(r[k] for r in summaries) for k in fields})


if __name__=="__main__":
    main()
