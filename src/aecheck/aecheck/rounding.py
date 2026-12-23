"""Diagnose the common error of subtracting two already rounded hourly fields."""
import json
from acquire import OUT, RAW, require, sha, expected
from compare import YEARS, KY_FILL, exact_round, save_table
import numpy as np


def inspect(path, year):
    blocks={k:[] for k in ("AE","AU","AL")}
    with path.open("rb") as f:
        for record in f:
            key=record[21:23].decode()
            if key in blocks:
                blocks[key].append(record[34:400])
    data={k:np.frombuffer(b"".join(group),dtype="S6").astype(np.int64).reshape(expected(year),61)
          for k,group in blocks.items()}
    ae,au,al=data["AE"],data["AU"],data["AL"]
    require(not any(np.any(np.isin(d,[KY_FILL,88888,88889])) for d in data.values()),
            "this diagnostic requires complete minutes")
    diff=ae-(au-al)
    delta=diff[:,60]
    avg=exact_round(np.sum(au[:,:60]-al[:,:60],axis=1),np.full(len(delta),60))
    return dict(year=year,hours=len(delta),minutes=len(delta)*60,
                minute_ae_differs_from_au_minus_al=int(np.count_nonzero(diff[:,:60])),
                hourly_ae_differs_from_rounded_mean_of_minute_differences=int(np.count_nonzero(ae[:,60]!=avg)),
                hourly_ae_differs_from_difference_of_hourly_values=int(np.count_nonzero(delta)),
                hourly_delta_p1=int(np.count_nonzero(delta==1)),hourly_delta_m1=int(np.count_nonzero(delta==-1)),
                hourly_abs_gt_1=int(np.count_nonzero(abs(delta)>1)),hourly_max_abs_nT=int(abs(delta).max()))


def main():
    hashes={x["name"]:x["sha256"] for x in json.loads((OUT/"kyoto_sources.json").read_text())}
    rows=[]
    for year in YEARS:
        path=RAW/f"kyoto_{year}.wdc"
        require(sha(path)==hashes[path.name],"unexpected digest")
        rows.append(inspect(path,year))
    save_table("rounding.csv",rows)
    for start in (2006,1997):
        print(start, {k:sum(r[k] for r in rows if r["year"]>=start)
                       for k in rows[0] if k not in {"year","hourly_max_abs_nT"}})


if __name__=="__main__":
    main()
