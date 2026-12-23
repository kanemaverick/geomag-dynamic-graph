"""Rebuild May's 144 positive-edge graphs from the official archive. No raw samples exported."""
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import csv
import gzip
import hashlib
import json
import math
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "study/data/hourly_qc.npz"
PHYS = ROOT / "evidence/physics"
PREDICTIONS = ROOT / "review/plots/may_forecast.csv"
LAND = ROOT / "evidence/data/ne_110m_land.geojson"
WORK = Path(__file__).resolve().parent
BEGIN = datetime(2024, 5, 9, 1)   # verification end
NT = 144
MODELS = {
    "gnn_dynamic_obs": "实测动态图", "gnn_identity": "单位图",
    "gnn_static_geo": "地理图", "gnn_dynamic_perm": "置换图",
    "nograph_station_gru": "全站无图 GRU", "mlp_dst_sw": "全局 MLP",
    "ridge_dst_sw": "岭回归", "obrien_mcpherron_2000": "环电流方程",
    "persistence": "持续性",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(262144), b""):
            h.update(block)
    return h.hexdigest()


def utc(t):
    return t.strftime("%Y-%m-%dT%H")


def load_slice(t0):
    # Read only the 12 historical hours and 144 interval hours. Keep RAM bounded.
    with zipfile.ZipFile(ARCHIVE) as z, z.open("B.npy") as handle:
        require(np.lib.format.read_magic(handle) == (1, 0), "archive format")
        shape, order, dtype = np.lib.format.read_array_header_1_0(handle)
        require(not order and shape == (113976, 68, 3) and dtype == np.dtype("<f8"), "B layout")
        stride = dtype.itemsize * shape[1] * 3
        left = (t0-12) * stride
        while left:
            block = handle.read(min(262144, left))
            require(block, "short archive")
            left -= len(block)
        raw = np.frombuffer(handle.read((NT+12)*stride), dtype=dtype).reshape(NT+12, shape[1], 3)
        horizontal = np.hypot(raw[:, :, 0], raw[:, :, 1])
        horizontal[~np.isfinite(horizontal)] = np.nan
        return np.diff(horizontal, axis=0)


def network(window):
    """Direct pairwise centering after selecting common valid differences."""
    require(window.shape[0] == 12, "window")
    active = np.array([len(x) >= 10 and np.var(x) > 1e-12
                       for col in window.T for x in [col[np.isfinite(col)]]])
    indices = np.flatnonzero(active)
    x = window[:, indices]
    i, j = np.triu_indices(len(indices), 1)
    common = np.isfinite(x[:, i]) & np.isfinite(x[:, j])
    n = common.sum(axis=0)
    def center(y):
        mu = np.where(common, y, 0).sum(axis=0) / np.maximum(n, 1)
        return np.where(common, y-mu, 0)
    a, b = center(x[:, i]), center(x[:, j])
    aa = (a*a).sum(axis=0)
    bb = (b*b).sum(axis=0)
    valid = (n >= 10) & (aa > n*1e-12) & (bb > n*1e-12)
    corr = (a*b).sum(axis=0) / np.sqrt(np.maximum(aa*bb, 1e-300))
    return indices, i[valid], j[valid], corr[valid]


def dipole(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon + 72.68)
    theta = np.radians(90 - 80.65)
    x = np.cos(lat)*np.cos(lon)*np.cos(theta) - np.sin(lat)*np.sin(theta)
    y = np.cos(lat)*np.sin(lon)
    return np.degrees(np.arctan2(y, x)) % 360


def magnetic_time(start, offset, mlon):
    declination = -23.44*np.cos(2*np.pi*(start.timetuple().tm_yday+10)/365.25)
    sun = dipole(declination, (12-start.hour-.5)*15)
    return (12 + (mlon-sun-offset)/15) % 24


def largest_component(adj):
    unseen, size = set(range(len(adj))), 0
    while unseen:
        frontier = [unseen.pop()]
        count = 0
        while frontier:
            count += 1
            for v in np.flatnonzero(adj[frontier.pop()]):
                if v in unseen:
                    unseen.remove(v)
                    frontier.append(v)
        size = max(count, size)
    return size / len(adj)


def metrics(i, j, corr, mlat, mlt):
    """Physics primary raw_t70 metrics, including degree, clustering and latitude cuts."""
    keep = corr >= .7
    m, n, ne = len(mlat), len(i), int(keep.sum())
    adj = np.zeros((m, m), dtype=int)
    adj[i[keep], j[keep]] = 1
    adj += adj.T.copy()
    degree = adj.sum(1)
    wedges = degree*(degree-1)
    triangles = (np.einsum("ik,kj->ij", adj, adj)*adj).sum(1)
    high, low = np.abs(mlat) >= 60, np.abs(mlat) < 40
    night = (mlt >= 18) | (mlt < 6)
    def subset(a, b):
        test = (a[i] & b[j]) | (a[j] & b[i])
        return int(test.sum()), int((test & keep).sum())
    def ratio(a, b):
        return a/b if b else math.nan
    nh, eh = subset(high, low)
    nr, er = subset(high, ~high)
    nn, en = subset(high & night, high & night)
    nd, ed = subset(high & ~night, high & ~night)
    hh, ll = subset(high, high), subset(low, low)
    nums = dict(n_active=m, n_high=int(high.sum()), n_low=int(low.sum()), n_possible_edges=n,
                n_edges=ne, n_possible_hl=nh, n_edges_hl=eh, n_possible_hrest=nr, n_edges_hrest=er,
                n_night_high=int((high & night).sum()), n_possible_night_high=nn, n_edges_night_high=en,
                mean_degree=2*ne/m, edge_density=ne/n,
                global_transitivity=triangles.sum()/wedges.sum() if wedges.sum() else 0.,
                mean_clustering=(triangles/np.maximum(1, wedges)).mean(), lcc_fraction=largest_component(adj),
                cross_lat_edge_frac=ratio(eh, ne), cross_lat_norm_density=ratio(eh, nh),
                high_rest_edge_frac=ratio(er, ne), high_rest_norm_density=ratio(er, nr),
                nightside_high_density=ratio(en, nn), dayside_high_density=ratio(ed, nd),
                density_hh=ratio(hh[1], hh[0]), density_ll=ratio(ll[1], ll[0]),
                cross_lat_enrichment=ratio(ratio(eh, nh), ne/n), mean_valid_corr=corr.mean())
    return nums, degree


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def predictions(observed):
    records = read_csv(PREDICTIONS)
    require(len(records) == NT*len(MODELS), "model count")
    out = {}
    for name, label in MODELS.items():
        data = [r for r in records if r["model"] == name]
        require(len(data) == NT, name)
        for k, row in enumerate(data):
            require(row["verify_end_utc"] == utc(BEGIN + timedelta(hours=k)), "verification axis")
            require(float(row["dst"]) == observed[k], "forecast Dst mismatch")
        out[name] = dict(label=label, pred=[[float(r["h"+str(j)]) for r in data] for j in (1, 2, 3)])
    return out


def check_snapshot(t, current, snapshots, site_rows, edge_rows, actual, codes, lat, lon, degrees):
    which = snapshots[t]
    tag = which["snapshot_id"]
    require(float(which["dst_nt"]) == current["dst"], tag + " Dst")
    require(int(which["n_edges_t70"]) == len(actual) and int(which["n_possible_edges"]) == current["pairs"],
            tag + " totals")
    nodes = [row for row in site_rows if row["snapshot_id"] == tag]
    require(len(nodes) == len(codes), tag + " node count")
    lookup = dict(zip(current["active"], degrees))
    for row in nodes:
        ix = codes.index(row["code"])
        require((row["is_active"] == "True") == (ix in lookup) and
                int(row["degree_t70"]) == lookup.get(ix, 0) and
                float(row["lat"]) == lat[ix] and float(row["lon"]) == lon[ix], tag + " node check")
    expected = {}
    for row in edge_rows:
        if row["snapshot_id"] == tag:
            key = tuple(sorted((row["code_u"], row["code_v"])))
            require(int(row["t_idx"]) == t and key not in expected, tag + " duplicated edge")
            expected[key] = float(row["pearson_r"])
    require(expected.keys() == actual.keys(), tag + " edge set differs")
    error = max(abs(expected[k]-actual[k]) for k in expected)
    require(error < 1e-12, tag + " correlation mismatch")
    return dict(snapshot=tag, edges=len(expected), max_abs_r_error=error)


def land_path():
    data = json.loads(LAND.read_text(encoding="utf-8"))
    rings = []
    for feature in data["features"]:
        g = feature["geometry"]
        require(g["type"] in ("Polygon", "MultiPolygon"), "geometry")
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            for ring in poly:
                rings.append("M"+" ".join(f"{3*(180+x):.2f},{3*(90-y):.2f}" for x,y in ring)+"Z")
    return "".join(rings)


def main():
    files = [ARCHIVE, LAND, PREDICTIONS, PHYS/"hourly_topology_2020_2024.csv.gz",
             PHYS/"snapshot_summary.csv", PHYS/"snapshot_nodes.csv", PHYS/"snapshot_edges.csv"]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
    require(hashes["study/data/hourly_qc.npz"] ==
            json.loads((PHYS/"manifest.json").read_text())["dataset"]["sha256"], "official archive hash")
    require(hashes["evidence/data/ne_110m_land.geojson"] ==
            "9e0729ee253ca7d7a5c4ae9395fb1902264c5377c52e224d13dd85010e2835d9", "basemap hash")
    with np.load(ARCHIVE, allow_pickle=False) as z:
        times = z["time"]
        t0 = int(times.searchsorted(np.datetime64(BEGIN-timedelta(hours=1))))
        require(np.array_equal(times[t0-12:t0+NT], np.arange(np.datetime64(BEGIN,"h")-13,
                np.datetime64(BEGIN,"h")+NT-1, dtype="datetime64[h]")), "UTC grid")
        observed = z["dst"][t0:t0+NT].tolist()
        codes = z["codes"].tolist()
        lat, lon, mlat, mlon = [z[key].astype(float) for key in ("lat", "lon", "mlat", "mlon")]
    offset = np.nanmedian((mlon-dipole(lat, lon)+180)%360-180)
    dh = load_slice(t0)
    snapshots = {int(r["t_idx"]):r for r in read_csv(PHYS/"snapshot_summary.csv")}
    nodes, edges = [read_csv(PHYS/f"snapshot_{name}.csv") for name in ("nodes", "edges")]
    with gzip.open(files[3], "rt", encoding="utf-8", newline="") as f:
        table = csv.reader(f)
        header = next(table)
        ref = [dict(zip(header, r)) for r in table if t0 <= int(r[0]) < t0+NT]
    require(len(ref) == NT, "missing hours")
    frames, checks, audits, peak_error = [], [], [], 0.
    for k, row in enumerate(ref):
        t, end = t0+k, BEGIN+timedelta(hours=k)
        start = end-timedelta(hours=1)
        require(int(row["t_idx"]) == t and row["time_end_utc"] == str(end)+"+00:00"
                and row["time_start_utc"] == str(start)+"+00:00" and float(row["dst"]) == observed[k],
                f"UTC/Dst mismatch {t}")
        active, i, j, corr = network(dh[k:k+12])
        mlt = magnetic_time(start, offset, mlon[active])
        stat, degree = metrics(i, j, corr, mlat[active], mlt)
        for name, value in stat.items():
            expected = float(row["raw_t70_"+name] or "nan")
            if math.isnan(expected) and math.isnan(value):
                continue
            diff = float(abs(value-expected))
            require(diff <= 1e-12, f"metric mismatch {t} {name} {value} {expected}")
            peak_error = max(peak_error, diff)
        keep = corr >= .7
        pairs = [(int(a), int(b)) for a, b in zip(active[i[keep]], active[j[keep]])]
        frame = dict(end=utc(end)+"Z", dst=observed[k], active=active.tolist(),
                     pairs=stat["n_possible_edges"], edges=pairs)
        frames.append(frame)
        checks.append(dict(verify_end_utc=frame["end"], t_idx=t, dst=observed[k], **stat))
        if t in snapshots:
            actual = {tuple(sorted((codes[a], codes[b]))):float(r) for (a,b),r in zip(pairs,corr[keep])}
            audits.append(check_snapshot(t, frame, snapshots, nodes, edges, actual, codes, lat, lon, degree))
    require(len(audits) == 4, "snapshot coverage")
    # Keep only station metadata for sites active in the demonstration, never field measurements.
    used = sorted(set(ix for f in frames for ix in f["active"]))
    sites = [dict(code=codes[ix], lat=lat[ix], lon=lon[ix]) for ix in used]
    lut = {old:new for new, old in enumerate(used)}
    for frame in frames:
        frame["active"] = [lut[x] for x in frame["active"]]
        frame["edges"] = [[lut[a],lut[b]] for a,b in frame["edges"]]
    data = dict(sites=sites, frames=frames, models=predictions(observed), land=land_path())
    (WORK/"data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",",":"),
                                            allow_nan=False)+"\n", encoding="utf-8")
    with (WORK/"hourly_check.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(checks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(checks)
    report = dict(numpy=np.__version__, source_sha256=hashes, derived_sha256=sha(WORK/"data.json"),
                  n_frames=NT, n_models=len(MODELS), n_metrics=len(stat), max_abs_error=peak_error,
                  unique_sites=len(used), edge_instances=sum(len(f["edges"]) for f in frames), snapshots=audits)
    (WORK/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print({k:v for k,v in report.items() if not k.endswith("sha256")})


if __name__ == "__main__":
    main()
