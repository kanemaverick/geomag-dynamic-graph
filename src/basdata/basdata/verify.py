"""Independent audit of the exported artifact against source rows on fixed dates."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone

import netCDF4
import numpy as np

from sources import LOG, NC, OUT, RAW, YEARS, require, sha, save_report


def verify():
    package = OUT / "polar.npz"
    metadata = json.loads((LOG / "interface.json").read_text())
    require(sha(package) == metadata["sha256"], "package checksum")
    with np.load(package, allow_pickle=False) as f:
        time, code, B, count, mlt = (f[k] for k in ("time", "code", "B", "count", "mlt"))
        require(np.array_equal(f["codes"], code), "code aliases")
        require(np.array_equal(time, np.arange("1997-01-01", "2009-01-01", dtype="datetime64[h]")), "time")
        omni = np.stack([f[k] for k in ("bz", "density", "speed", "pressure", "dst", "ae", "al", "au")], axis=1)
    with (LOG / "station_coverage.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    blocked = set("ABK DIK CCS TIK CWE PBK BRW CMO YKC FCC GWR PBQ SNK NAQ LRV HER HON KAK SJG".split())
    train_rank = [(sum(int(row[str(y)]) for y in range(1997, 2005)), row["code"]) for row in rows]
    wanted = sorted([(h, c) for h, c in train_rank if c not in blocked and h > 0], key=lambda x: (-x[0], x[1]))[:68]
    require(code.tolist() == [s for h, s in wanted], "train selection")
    np.testing.assert_array_equal((count[:70128] >= 8).sum(0), [h for h, s in wanted])
    years = time.astype("datetime64[Y]").astype(int)+1970
    for year in YEARS:
        data = np.loadtxt(RAW/"omni"/f"omni2_{year}.dat", usecols=[16, 23, 24, 28, 40, 41, 52, 53])
        data[data == [999.9, 999.9, 9999, 99.99, 99999, 9999, 99999, 99999]] = np.nan
        np.testing.assert_array_equal(omni[years == year], data)
    # Fixed hours, chosen by the calendar only. Include both padded month edges and leap days.
    probes = ["1997-01-01T00", "1997-01-31T23", "1997-02-01T00", "2000-02-29T23",
              "2004-12-31T23", "2005-01-01T00", "2005-12-31T23", "2006-01-01T00",
              "2008-02-29T12", "2008-12-31T23"]
    good = 0
    with netCDF4.Dataset(NC) as ds:
        for label in probes:
            t = np.datetime64(label)
            i = np.searchsorted(time, t)
            ym = label[:7].replace("-", "")
            day, hour = int(label[8:10]), int(label[11:13])
            # Slice by stored UTC timestamps, independent of the production tick/index code.
            times = ds[f"filled_bin_times_{ym}"][:]
            where = np.flatnonzero((times[2] == day) & (times[3] == hour) &
                                   (times[1] == int(ym[-2:])) & (times[0] == int(ym[:4])))
            a = slice(where.min(), where.max()+1)
            require(a.stop-a.start == len(where), "noncontiguous hour")
            stations = np.array([b"".join(chars).decode() for chars in
                                ds[f"filled_bin_contrib_stations_{ym}"][:, a].T])
            x = np.stack([ds[f"filled_bin_data_{ym}_{v}"][0, a].filled(np.nan)
                          for v in ("theta", "phi", "r")], axis=1)
            lon = ds[f"filled_bin_longs_{ym}"][0, a].filled(np.nan)
            for j, s in enumerate(code):
                mask = (stations == s) & np.isfinite(x).all(1)
                require(mask.sum() == count[i, j], "slot count")
                if mask.sum() >= 8:
                    good += 1
                    expected = np.mean(x[mask], axis=0) * [-1, 1, -1]
                    np.testing.assert_allclose(B[i, j], expected, atol=1e-10, rtol=0.)
                    z = np.mean(np.exp(1j * lon[mask]*np.pi/180))
                    delta = np.angle(z) - mlt[i, j]*np.pi/12
                    require(abs(np.angle(np.exp(1j*delta))) < 1e-10, "MLT")
                else:
                    require(np.isnan(B[i, j]).all() and np.isnan(mlt[i, j]), "missing")
    checks = dict(verified_utc=datetime.now(timezone.utc).isoformat(), sha256=metadata["sha256"],
                  hours=len(time), station_hours=len(code)*len(probes), valid_checked=good,
                  checked_times_utc=probes, omni_reparsed_values=int(omni.size),
                  train_rank_from_year_counts=True, all_checks_passed=True)
    save_report("verification.json", checks)
    print(checks)


if __name__ == "__main__":
    verify()
