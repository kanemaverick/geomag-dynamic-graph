"""Recreate raw phase counts from the official local WDC archive. One process, no writes to inputs."""
import csv
import gzip
import json
from pathlib import Path
import shutil
import sys
import zipfile

import replay as rp
import numpy as np

check = rp.check
OUT = rp.OUT
ARCHIVE = OUT.parents[1]/"study/data/hourly_qc.npz"
PHYS = OUT.parent/"physics"
QUIET = PHYS/"controls_dst50_nonoverlap.csv"
RISK = PHYS/"controls_at_risk_dst50_nonoverlap.csv"
TOPOLOGY = PHYS/"hourly_topology_2020_2024.csv.gz"
SUMMARY = PHYS/"summary_statistics.csv"
FIRST, STOP = 96432, 113976
EPS, CUT = 1e-12, .7


def stamps(t):
    return rp.utc(t).replace("T"," ").replace("Z","+00:00")


def anchors(dst):
    # Reconstruct event identifiers (the 48 h non-overlap screen can leave gaps).
    crosses = [FIRST+i for i in range(24,len(dst)) if dst[i] <= -50 < min(dst[i-24:i])]
    retained = {}
    prev = 0
    for eid, e in enumerate(crosses,1):
        if e >= prev+48:
            retained[eid] = e
            prev = e
    check((len(crosses),len(retained)) == (50,49), "original events")
    groups = {"event":retained}
    for name, file in (("quiet",QUIET),("at_risk",RISK)):
        aligned = {}
        for row in rp.read(file):
            eid, e, c = (int(row[k]) for k in ("event_id","event_t_idx","control_t_idx"))
            check(row["matched"]=="True" and retained[eid]==e and
                  eid not in aligned and c not in aligned.values(), "input pair keys")
            check(row["event_time_start_utc"]==stamps(e) and
                  row["control_time_start_utc"]==stamps(c) and
                  row["control_time_end_utc"]==stamps(c+1), "input timestamps")
            check(FIRST+36<=c<STOP-12 and np.all(dst[c-FIRST-24:c-FIRST+13] > -50), "control axis")
            aligned[eid] = c
        check(sorted(aligned)==sorted(retained), "unmatched events")
        groups[name] = aligned
    return groups


def load_dh():
    """Read in small chronological chunks, retaining only test-period differences in memory."""
    dh = np.empty((STOP-FIRST, 68))
    with zipfile.ZipFile(ARCHIVE) as z, z.open("B.npy") as f:
        check(np.lib.format.read_magic(f)==(1,0), "B format")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        check(shape==(STOP,68,3) and not fortran and dtype==np.dtype("<f8"), "B layout")
        stride = 68*3*dtype.itemsize
        left = FIRST*stride
        while left:
            chunk = f.read(min(262144,left))
            check(chunk, "archive truncated")
            left -= len(chunk)
        previous = np.full(68,np.nan)
        for a in range(0,len(dh),128):
            b = min(a+128,len(dh))
            raw = np.frombuffer(f.read((b-a)*stride),dtype=dtype).reshape(b-a,68,3)
            h = np.hypot(raw[:,:,0],raw[:,:,1])
            h[~np.isfinite(h)] = np.nan
            dh[a:b] = np.diff(h, axis=0, prepend=previous[None,:])
            previous = h[-1].copy()
    return dh


def reference():
    output = {}
    with gzip.open(TOPOLOGY, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        fields = [header.index("raw_t70_"+k) for k in
                  ("n_active","n_possible_edges","n_edges","edge_density")]
        for row in reader:
            t = int(row[0])
            if FIRST<=t<STOP:
                check(t not in output and row[1]==stamps(t) and row[2]==stamps(t+1), "reference axis")
                output[t] = tuple(float(row[p]) for p in fields)
    check(len(output) == STOP-FIRST, "reference length")
    return output


def old_graph(x):
    """Replicate original criteria and map pair masks back to full station indices."""
    valid, edges = [np.zeros((x.shape[1],x.shape[1]),bool) for _ in range(2)]
    present = np.isfinite(x)
    n = present.sum(0)
    mu = np.where(present,x,0).sum(0)/np.maximum(n,1)
    ss = np.where(present,(x-mu)**2,0).sum(0)
    active = np.flatnonzero((n>=10) & (ss>EPS*n))
    i,j = np.triu_indices(len(active),1)
    i,j = active[i],active[j]
    mask = present[:,i] & present[:,j]
    count = mask.sum(0)
    def centered(values):
        mean = np.where(mask,values,0).sum(0)/np.maximum(count,1)
        return np.where(mask,values-mean,0)
    a,b = centered(x[:,i]),centered(x[:,j])
    aa,bb = (a*a).sum(0),(b*b).sum(0)
    ok = (count>=10) & (aa>EPS*count) & (bb>EPS*count)
    corr = (a*b).sum(0)/np.sqrt(np.maximum(aa*bb,1e-300))
    valid[i,j] = ok
    edges[i,j] = ok & (corr>=CUT)
    return len(active), valid, edges


def phase_counts(x):
    """Compare direct relative rotations to independent per-pair circular correlation via FFT."""
    check(x.ndim==2 and x.shape[0]==12, "each endpoint must have 12 differences")
    complete = np.flatnonzero(np.isfinite(x).all(axis=0))
    complete = complete[np.var(x[:,complete],axis=0)>EPS]
    check(len(complete)>=2, "no complete station pairs")
    y = x[:,complete]
    z = y-y.mean(axis=0)
    power = np.sum(z*z,axis=0)
    z /= np.sqrt(power)
    a,b = np.triu_indices(len(complete),1)
    corr = np.empty((12,len(a)))
    for k in range(12):
        # i < j, shift the second waveform forward by k slots, retaining lag zero.
        corr[k] = np.einsum("ti,tj->ij",z,np.roll(z,k,axis=0))[a,b]
    check(np.max(np.abs(corr.mean(axis=0)))<1e-12, "centered phase identity")
    passing = corr>=CUT
    # Subtract each station's first value before centering in this second calculation.
    q = y-y[0]
    q -= q.mean(axis=0)
    norm = np.sqrt((q*q).sum(axis=0))
    freq = np.fft.rfft(q,axis=0)
    independent = np.fft.irfft(freq[:,a]*np.conj(freq[:,b]),n=12,axis=0)/(norm[a]*norm[b])
    discrepancy = np.max(np.abs(independent-corr))
    check(discrepancy < 1e-12 and np.array_equal(passing,independent>=CUT), "shift-mask disagreement")
    hits = passing.sum(axis=1)
    check(abs(np.mean((independent>=CUT).mean(axis=0)) - hits.sum()/(12*len(a))) < 1e-14,
          "pair average versus shift average")
    return complete, complete[a], complete[b], passing[0], hits.tolist(), float(discrepancy)


def count(x, ref):
    n10, valid, old_edges = old_graph(x)
    p10, e10 = int(valid.sum()), int(old_edges.sum())
    check((n10,p10,e10,e10/p10) == ref, "observed 10-point network changed")
    active, i, j, synchronous, hits, discrepancy = phase_counts(x)
    check(valid[i,j].all() and np.array_equal(synchronous,old_edges[i,j]),
          "D0 not exactly original edges induced by complete stations")
    row = dict(n_active10=n10, pairs10=p10, edges10=e10, n_complete=len(active), pairs=len(i),
               **dict(zip(rp.SHIFTS,hits)), total_shift_edges=sum(hits))
    row.update(dict(zip(rp.METRICS,rp.from_counts(row))))
    return row, discrepancy


def confirm_original(records):
    labels = {"dst50_nonoverlap":"event_minus_quiet",
              "dst50_nonoverlap_vs_at_risk":"event_minus_at_risk"}
    reference_did = {labels[r["analysis_label"]]:float(r["did_mean"]) for r in rp.read(SUMMARY)
                     if r["analysis_label"] in labels and r["metric"]=="raw_t70_edge_density"}
    check(len(reference_did)==2, "missing published contrast")
    for row in records:
        if row["effect"] in reference_did:
            check(abs(reference_did[row["effect"]]-row["D10_change"]) < 1e-14,
                  "published original contrast mismatch")


def main():
    sources = [ARCHIVE,QUIET,RISK,TOPOLOGY,SUMMARY]
    hashes = {str(p.relative_to(OUT.parents[1])):rp.sha(p) for p in sources}
    check(hashes["study/data/hourly_qc.npz"] == json.loads((PHYS/"manifest.json").read_text())["dataset"]["sha256"],
          "official archive SHA-256")
    with np.load(ARCHIVE,allow_pickle=False) as z:
        check(np.array_equal(z["time"], np.arange("2012-01-01T00","2025-01-01T00",dtype="datetime64[h]")),
              "archive clock")
        dst = z["dst"][FIRST:]
    check(np.isfinite(dst).all(), "missing Dst")
    groups = anchors(dst)
    ref = reference()
    dh = load_dh()
    rows, max_error = [], 0.
    print("Python",sys.version.split()[0],"NumPy",np.__version__,"one thread; one endpoint at a time")
    for eid,e in groups["event"].items():
        for group, mapping in groups.items():
            anchor = mapping[eid]
            for window,lags in rp.WINDOWS.items():
                for lag in lags:
                    t = anchor+lag
                    k = t-FIRST
                    check(k>=12 and k<len(dh), "window bounds")
                    row, diff = count(dh[k-11:k+1],ref[t])
                    max_error = max(max_error, diff)
                    rows.append(dict(event_id=eid, event_t_idx=e, event_start_utc=rp.utc(e),
                        group=group, anchor_t_idx=anchor, anchor_start_utc=rp.utc(anchor),
                        window=window, lag_h=lag,t_idx=t,time_start_utc=rp.utc(t),time_end_utc=rp.utc(t+1),**row))
    tables = rp.tables(rows)
    confirm_original(tables["restriction"])
    print("PASS 49 three-way matches, 1911 original denominators and densities, D0 induced subgraphs")
    print("PASS two original published differences in differences, all shifts and pair-first expectations")
    pair_count = sum(r["pairs"] for r in rows)
    print("Pair-window count",pair_count,"phase evaluations",12*pair_count,"max direct vs FFT |r difference|",max_error)
    print(rp.encode(tables["summary"]).decode().strip())
    (OUT/"code").mkdir(parents=True,exist_ok=True)
    digests = {}
    for name, records in {"raw_counts":rows, **tables}.items():
        path = OUT/(name+".csv")
        path.write_bytes(rp.encode(records))
        digests[path.name] = rp.sha(path)
    manifest = dict(python=sys.version.split()[0], numpy=np.__version__, seed=rp.SEED, draws=rp.REPS,
                    max_abs_correlation_discrepancy=max_error, pair_windows=pair_count,
                    source_sha256=hashes,output_sha256=digests)
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    if rp.HERE != OUT/"code":
        for name in ("compute.py","replay.py","test_phase.py"):
            shutil.copyfile(rp.HERE/name,OUT/"code"/name)


if __name__=="__main__":
    main()
