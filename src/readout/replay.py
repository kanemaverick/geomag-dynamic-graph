"""Replay only 294 preselected CPU readouts. Requires the original local research tree."""
import sys
sys.dont_write_bytecode = True
import csv
import gzip
import hashlib
import io
import json
import zipfile
import argparse
import shutil
from pathlib import Path
from verify import (HERE,OUT,ARMS,REGIONS,CHECK_REGIONS,FILES,SEED_KEYS,check,sha,rows,
                    encode,region_flags,tables,recheck,compare,np)

ROOT = HERE.parents[1]
MODEL = ROOT/"evidence/model"
SRC = MODEL/"code/exp_gnn_dst"
QC = ROOT/"study/data/hourly_qc.npz"
PAIRS = [ROOT/"evidence/physics"/("controls"+suffix+"_dst50_nonoverlap.csv") for suffix in ("","_at_risk")]
PRED = MODEL/"final_test/predictions_test.csv.gz"
INTERP = MODEL/"interpretation"
GROUPS = INTERP/"event_pre12h_group_attention.csv"
SUMMARY = INTERP/"region_enrichment_summary.csv"
STATIONS = INTERP/"station_attention_summary.csv"
TOP = INTERP/"occlusion_per_timestamp.csv"
PACK = MODEL/"offline_dst.zip"


def provenance():
    sources = [PACK,PRED,GROUPS,SUMMARY,STATIONS,TOP,SRC/"scripts/offline_dst.py",
               SRC/"scripts/run_interpretation.py"]+[SRC/"src"/(name+".py") for name in
                                                       ("config","dataset","models","train","__init__")]
    frozen = json.loads((MODEL/"checksums.json").read_text(encoding="utf-8"))
    hashes = {}
    for p in sources+[QC,*PAIRS]:
        value = sha(p)
        if p in sources:
            check(frozen[p.relative_to(MODEL).as_posix()]["sha256"]==value,"source hash "+p.name)
        hashes[p.relative_to(ROOT).as_posix()] = value
    return hashes


def selection(time,dst):
    q,r = [list(rows(p)) for p in PAIRS]
    check(len(q)==len(r)==49,"pair counts")
    paired = {}
    for quiet,risk in zip(q,r):
        eid = int(quiet["event_id"])
        check(eid not in paired and int(risk["event_id"])==eid and
              quiet["matched"]==risk["matched"]=="True","pair id")
        def index(row,kind):
            i = int(row[kind+"_t_idx"])
            check(row[kind+"_time_start_utc"]==str(time[i]).replace("T"," ")+":00:00+00:00","start")
            return i
        base = index(quiet,"event")
        check(base==index(risk,"event") and dst[base]<=-50 and (dst[base-24:base]>-50).all(),
              "event and crossing")
        paired[eid] = (base,index(quiet,"control"),index(risk,"control"))
    ids = sorted(paired)
    anchors = np.array([paired[i] for i in ids])
    check((np.diff(anchors[:,0])>=48).all() and len(np.unique(anchors[:,:,None]-[1,2]))==294,
          "spacing or repeated hour")
    return ids,anchors


def selected_b(anchors,ntime):
    """Read B sequentially from the QC zip. Hold just 61 h per anchor, never write observations."""
    selected = np.unique(anchors.ravel()[:,None]+np.arange(-61,0))
    check(0<=selected.min() and selected.max()<ntime,"history bounds")
    with zipfile.ZipFile(QC) as archive,archive.open("B.npy") as f:
        check(np.lib.format.read_magic(f)==(1,0),"B header")
        shape,fortran,dtype = np.lib.format.read_array_header_1_0(f)
        check(shape==(ntime,68,3) and not fortran and dtype==np.dtype("<f8"),"B dimensions")
        out = np.empty((len(selected),68,3),dtype=dtype)
        for i in range(0,ntime,512):
            stop = min(i+512,ntime)
            chunk = np.frombuffer(f.read((stop-i)*68*3*dtype.itemsize),dtype=dtype).reshape(-1,68,3)
            a,b = np.searchsorted(selected,[i,stop])
            out[a:b] = chunk[selected[a:b]-i]
        check(f.read(1)==b"","B length")
    return selected,out


def weights(raw,off,torch):
    """Read inert NPZ tensors from the verified zip without extracting the pack."""
    with zipfile.ZipFile(PACK) as z:
        hashes = {line[66:]:line[:64] for line in z.read("SHA256SUMS").decode().splitlines()}
        def checked(key):
            data = z.read(key)
            check(hashlib.sha256(data).hexdigest()==hashes[key],"weight checksum")
            return data
        cfg = json.loads(checked("preprocessing.json"))
        check(cfg["format"]=="StationGNN-dynamic_obs-v1" and
              json.loads(json.dumps(off.CFG.to_dict()))==cfg["config"],"model configuration")
        check(raw["codes"].tolist()==cfg["station_order"] and len(set(cfg["station_order"]))==68,
              "fixed station order")
        for k in ("mlat","mlon"):
            np.testing.assert_array_equal(raw[k].astype("f4"),np.asarray(cfg[k],"f4"))
        models = {}
        for s in off.SEEDS:
            m = off.StationGNN(12,14,off.CFG)
            with np.load(io.BytesIO(checked(f"seed_{s}.npz")),allow_pickle=False) as tensors:
                m.load_state_dict({k:torch.from_numpy(tensors[k]) for k in tensors.files},strict=True)
            models[s] = m.eval()
    return cfg["stats"],models


def archived_predictions(stamps,seeds):
    keys = {str(t)+":00:00Z":i for i,t in enumerate(stamps.ravel())}
    y = np.full((len(keys),3,3),np.nan)
    with gzip.open(PRED,"rt",encoding="utf-8",newline="") as f:
        reader = csv.reader(f)
        check(next(reader)=="time_utc obs_t obs_h1 obs_h2 obs_h3 model seed pred_h1 pred_h2 pred_h3".split(),
              "prediction columns")
        for row in reader:
            if row[5]=="gnn_dynamic_obs" and row[0] in keys:
                i = keys[row[0]],seeds.index(int(row[6]))
                check(np.isnan(y[i]).all(),"duplicate archived prediction")
                y[i] = row[7:10]
    check(np.isfinite(y).all(),"archive coverage")
    return y.reshape(stamps.shape+(3,3))


def infer(raw,anchors,off,torch):
    stats,models = weights(raw,off,torch)
    selected,mag = selected_b(anchors,len(raw["time"]))
    dims = (len(anchors),2,3)
    x = np.empty(dims+(68,),np.float32)
    valid = np.empty(x.shape,bool)
    pred = np.empty(dims+(3,3),float)
    # Capture existing readout logits without changing the forward pass.
    logits = {}
    def capture(seed):
        def save(module,args,out):
            logits[seed] = out.squeeze(-1)
        return save
    handles = [model.readout.att_net.register_forward_hook(capture(s)) for s,model in models.items()]
    with torch.inference_mode():
        for (i,arm),base in np.ndenumerate(anchors):
            if i%10==0 and arm==0:
                print("CPU paired events completed",i,flush=True)
            span = np.arange(base-61,base)
            b = {k:raw[k] for k in off.STATIC}
            b.update({k:raw[k][span] for k in (*off.GLOBAL,"time")})
            b["B"] = mag[np.searchsorted(selected,span)]
            f = off.features(b,stats)
            ends = np.array([60,59],dtype=np.int64)
            logits.clear()
            predictions,mask,_ = off.batch(models,b,f,ends)
            pred[i,:,arm] = predictions.transpose(1,0,2)
            # Independent check of each 12-step difference mask against the original B window.
            h = np.sqrt(b["B"][:,:,0]**2+b["B"][:,:,1]**2)
            window = h[ends[:,None]+np.arange(-12,1)]
            expected = np.isfinite(np.diff(window,axis=1)).sum(axis=1)>=10
            np.testing.assert_array_equal(mask,expected)
            valid[i,:,arm] = expected
            mask = torch.from_numpy(mask)
            values = []
            for s in off.SEEDS:
                scores = logits[s].masked_fill(~(mask>0.5),-1e9)
                w = torch.softmax(scores,dim=-1)*mask
                total = w.sum(dim=-1,keepdim=True)
                check((total>1e-8).all().item(),"all stations invalid")
                values.append((w/total.clamp(min=1e-8)).numpy())
            x[i,:,arm] = np.mean(values,axis=0)
    for h in handles:
        h.remove()
    return x,valid,pred


def pack_rows(ids,anchors,time,x,valid,aur,night):
    for i,eid in enumerate(ids):
        for h in (1,2):
            for a,arm in enumerate(ARMS):
                start = anchors[i,a]
                for j in range(68):
                    k = (i,h-1,a,j)
                    yield dict(event_id=eid,lead_h=h,arm=arm,anchor_start_utc=str(time[start]),
                               hour_start_utc=str(time[start-h]),station=j+1,valid=int(valid[k]),
                               auroral=int(aur[k]),night=int(night[k]),weight=float(x[k]))


def audits(ids,x,valid,aur,night,mlt,raw,pred,reference,outputs):
    index = {eid:i for i,eid in enumerate(ids)}
    lat = np.abs(raw["mlat"].astype(np.float32))
    sectors = dict(zip(REGIONS,(aur,aur & night,night)))
    sectors.update(low_mid_lt50=np.broadcast_to(lat<50,night.shape),dayside_06_18=~night)
    keyset = set()
    residuals = []
    gaps = {}
    for r in rows(GROUPS):
        i,h,g = index[int(r["event_id"])],int(r["lead_h"])-1,r["group"]
        check((i,h,g) not in keyset and h in (0,1),"duplicate group")
        keyset.add((i,h,g))
        for a,side in enumerate(("storm","ctrl")):
            k = i,h,a
            m = valid[k]
            region = m & sectors[g][k]
            check(m.sum()==int(r[side+"_n_valid_total"]) and region.sum()==int(r[side+"_n_valid_group"]),
                  "archived mask counts")
            u = region.sum()/m.sum()
            check(abs(u-float(r[side+"_u"]))<1e-12,"uniform share")
            w = float(x[k][region].sum())
            gaps[i,h,a,g] = (w-u-float(r[side+"_excess"]))*100
            residuals.append(abs(gaps[i,h,a,g]))
    check(len(keyset)==49*2*5,"group coverage")
    station_ref = {r["code"]:r for r in rows(STATIONS)}
    station_errors = []
    for j,code in enumerate(raw["codes"]):
        for a,side in enumerate(("storm","ctrl")):
            m = valid[:,:,a,j]
            check(m.sum()==int(station_ref[code][side+"_n_obs"]),"station counts")
            if m.any():
                station_errors.append(abs(x[:,:,a,j][m].mean(dtype=float)-
                                       float(station_ref[code][side+"_mean_att"]))*100)
    top_rows = list(rows(TOP))
    check(len(top_rows)==98,"event maxima coverage")
    top_matches = 0
    for r in top_rows:
        k = index[int(r["event_id"])],int(r["lead_h"])-1,0
        j = raw["codes"].tolist().index(r["top1_code"])
        top_matches += int(x[k].argmax()==j)
        check(valid[k].sum()==int(r["n_valid"]) and abs(mlt[k][j]-float(r["top1_mlt"]))<1e-5,
              "event valid stations / MLT")
    gpu = {r["group"]:r for r in rows(SUMMARY)}
    deltas = []
    for row in outputs["effect"]:
        if row["basis"]=="available" and row["contrast"]=="event_minus_quiet":
            ref = gpu[row["region"]]
            deltas.append(dict(region=row["region"],**{col:row[col]-100*float(ref["paired_diff_excess_"+label])
                          for col,label in [("estimate_pp","mean"),("ci95_lo_pp","ci95_lo"),("ci95_hi_pp","ci95_hi")]}))
    err = np.abs(pred-reference)
    ens = np.abs(pred.mean(axis=-2)-reference.mean(axis=-2))
    audit = dict(mask_bits_checked=int(valid.size),mask_mismatches=0,
                 gpu_sector_counts_checked=len(residuals),gpu_sector_count_mismatches=0,
                 gpu_station_counts_checked=68*2,gpu_station_count_mismatches=0,
                 event_top1_agreement=top_matches,event_top1_n=98,
                 max_sector_excess_abs_pp=max(residuals),
                 max_station_mean_weight_abs_pp=max(station_errors),
                 baseline_cpu_minus_gpu_pp=deltas,
                 prediction_values=int(err.size),ensemble_values=int(ens.size),
                 max_seed_abs_nT=err.max(),max_ensemble_abs_nT=ens.max(),
                 by_seed_abs_max_nT=err.max(axis=(0,1,2,4)).tolist(),
                 by_arm_ensemble_abs_max_nT=ens.max(axis=(0,1,3)).tolist())
    print(json.dumps(audit,ensure_ascii=False,indent=2))
    differences = []
    for i,eid in enumerate(ids):
        for h in range(2):
            for a,arm in enumerate(ARMS):
                delta = pred[i,h,a]-reference[i,h,a]
                differences.append(dict(event_id=eid,lead_h=h+1,arm=arm,
                    **{f"seed_{seed}_h{j+1}_nT":delta[s,j] for s,seed in enumerate(SEED_KEYS)
                       for j in range(3)},
                    **{g+"_pp":gaps.get((i,h,a,g)) for g in CHECK_REGIONS}))
    return audit,differences


def run():
    hashes = provenance()
    sys.path.insert(0,str(SRC/"scripts"))
    import offline_dst as off
    from src.dataset import compute_subsolar_mlon_deg
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(20261223)
    check(torch.empty(0).device.type=="cpu","CPU required")
    with np.load(QC,allow_pickle=False) as f:
        raw = {k:f[k] for k in (*off.STATIC,*off.GLOBAL,"time")}
    time = raw["time"].astype("datetime64[h]")
    check(np.all(np.diff(time)==np.timedelta64(1,"h")),"hourly grid")
    ids,anchors = selection(time,raw["dst"])
    t = anchors[:,None,:]-np.array([1,2])[None,:,None]
    ref = archived_predictions(time[t],off.SEEDS)
    print("PASS hashes, 49 matched triplets, all 294 prediction origins",flush=True)
    x,valid,pred = infer(raw,anchors,off,torch)
    sun = compute_subsolar_mlon_deg(time[t].ravel()).reshape(t.shape)
    mlt = (12.+(raw["mlon"].astype("f4")-sun[...,None])/15.)%24.
    lat = np.broadcast_to(raw["mlat"].astype("f4"),mlt.shape)
    aur,night = region_flags(lat,mlt)
    outputs = tables(ids,x,valid,aur,night)
    audit,diffs = audits(ids,x,valid,aur,night,mlt,raw,pred,ref,outputs)
    for r in outputs["effect"]:
        print(r["region"],r["basis"],r["contrast"],*(round(r[k],5) for k in
              ("estimate_pp","ci95_lo_pp","ci95_hi_pp")))
    print("Support",outputs["availability"][-1])
    print("Empty regions",[(r["region"],r["basis"],r["arm"],r["empty_hours"])
                             for r in outputs["levels"] if r["empty_hours"]])
    audit.update(source_sha256=hashes,python=sys.version.split()[0],numpy=np.__version__,
                 torch=torch.__version__,pandas=off.pd.__version__,device="cpu",batch_size=2,
                 seeds=list(off.SEEDS),arms=list(ARMS))
    return audit,outputs,list(pack_rows(ids,anchors,time,x,valid,aur,night)),diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="rebuild evidence/readout, default prints only")
    args = parser.parse_args()
    audit,outputs,records,diffs = run()
    # Round-trip both anonymous tables before publishing.
    blobs = {}
    loaded = []
    for name,table in (("readout",records),("differences",diffs)):
        blob = gzip.compress(encode(table),mtime=0)
        blobs[name+".csv.gz"] = blob
        loaded.append(list(csv.DictReader(io.StringIO(gzip.decompress(blob).decode("utf-8")))))
    compare(outputs,recheck(*loaded,audit))
    print("PASS independent reconstruction from compressed tables")
    if args.write:
        OUT.mkdir(parents=True,exist_ok=True)
        blobs["audit.json"] = (json.dumps(audit,indent=2)+"\n").encode("utf-8")
        for k,table in outputs.items():
            blobs[k+".csv"] = encode(table)
        for name,data in blobs.items():
            (OUT/name).write_bytes(data)
        if HERE!=OUT:
            for name in FILES:
                if name not in blobs:
                    shutil.copyfile(HERE/name,OUT/name)
        (OUT/"SHA256SUMS").write_text("".join(sha(OUT/p)+"  "+p+"\n" for p in FILES),encoding="utf-8")
        print("PASS evidence/readout export")


if __name__=="__main__":
    main()
