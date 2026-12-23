"""Only request the Best Available numeric versionCode, no additional field values."""
from collections import Counter
import csv
from datetime import datetime,timedelta
import json
from acquire import ORDER, RAW, OUT, get, require, expected


def verify(path, year):
    rows=Counter()
    start=datetime(year,1,1)
    mins=[f"{j:02d}:00Z" for j in range(60)]
    with path.open(encoding="ascii") as f:
        for n,line in enumerate(f):
            stamp,value=line.rstrip().split(",")
            if n%60==0:
                base=(start+timedelta(hours=n//60)).strftime("%Y-%m-%dT%H:")
            require(stamp.replace(".000Z","Z")==base+mins[n%60],"version date or cadence mismatch")
            require(len(value)==2 and value.isdigit(),"versionCode type")
            rows[value]+=1
    require(sum(rows.values())==expected(year)*60,"minute code count")
    return rows


def main():
    sources=[]
    result=[]
    for year in ORDER:
        query=(f"/data?id=min_ae&parameters=Time,versionCode&time.min={year}-01-01T00:00:00Z"
               f"&time.max={year+1}-01-01T00:00:00Z&format=csv")
        name=f"codes_{year}.csv"
        sources.append(get(name,query,year))
        (OUT/"version_sources.json").write_text(json.dumps(sources,indent=2)+"\n")
        count=verify(RAW/name,year)
        print(year,dict(count),flush=True)
        for code,minutes in sorted(count.items()):
            result.append(dict(year=year,versionCode=code,processing_level=code[0],
                               generation=code[1],minutes=minutes))
    with (OUT/"version_counts.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(sorted(result,key=lambda d:(d["year"],d["versionCode"])))


if __name__=="__main__":
    main()
