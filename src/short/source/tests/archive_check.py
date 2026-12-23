"""Post-run audit against the archive. Check forecasts, time strata, input support,
hashes, missing values and event-level errors without exporting observations.
"""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_io import (load_all_events, load_event_times_audit, _read_event_bytes,
                         _parse_gm_text, extract_clean_supermag_acknowledgment)
from src.dataset import (HORIZONS, OMNI_SELECTED_NAMES, OMNI_SELECTED_IDX, build_raw_windows,
                         fit_causal_scaler, encode_window_tensors)

def check(data, times, d, write):
    events,ack=load_all_events(data)
    times=load_event_times_audit(times)
    ea=pd.read_csv(d/'event_audit.csv',keep_default_na=False).set_index('event_id')
    meta=json.loads((d/'run_metadata.json').read_text(encoding='utf-8'))
    assert ack == meta['supermag_acknowledgment_clean']
    windows=build_raw_windows(events)
    scaler=fit_causal_scaler([w for w in windows if w.split=='train'])
    for name,val in scaler.to_dict().items():
        np.testing.assert_allclose(val,meta['scaler_train_only'][name],rtol=1e-10,atol=1e-10)
    print("Training-only scaler matches frozen values.")
    rows=[]; truth=[]; headers=set()
    for ev in events:
        i=ev.event_id
        au=ea.loc[i]
        t0=times[i].t0_utc
        assert (au.gm_sha256,au.omni_sha256)==(ev.gm_sha256,ev.omni_sha256)
        assert (au.kind,au.deltaP_over_P,au.t0_table1_utc)==(times[i].kind,times[i].delta_p_over_p,str(t0))
        gm,_=_read_event_bytes(data,ev.event_name)
        _,hd=_parse_gm_text(gm.decode())
        headers.add(extract_clean_supermag_acknowledgment(hd))
        stamps=ev.timestamps
        x=ev.omni_array[:,OMNI_SELECTED_IDX]
        vals=np.stack([r for rec in ev.gm_records for r in rec.values()])
        sizes=[len(rec) for rec in ev.gm_records]
        missing=~np.isfinite(vals[:,:3])
        n=len(stamps)
        assert all(b-a==timedelta(minutes=1) for a,b in zip(stamps,stamps[1:]))
        assert n==au.common_minutes and n==min(ev.omni_total_minutes,au.omni_minutes)-(19 if i==15 else 0)
        assert ev.gm_total_minutes==au.gm_minutes and ev.omni_total_minutes==au.omni_minutes
        ws=[w for w in windows if w.event_id==i]
        pre=sum(w.utc<t0 for w in ws)
        assert len(ws)==n-30==au.n_valid_windows and (pre,len(ws)-pre)==(au.n_pre,au.n_post)
        nodes=[len(w.active_stations) for w in ws]
        row=dict(event_id=i,split=ev.split,common_start=str(stamps[0]),common_end=str(stamps[-1]),
                 common_minutes=n,segments=1,issue_count=len(ws),pre=pre,post=len(ws)-pre,
                 record_size_min=min(sizes),record_size_max=max(sizes),station_rows=len(vals),
                 missing_NEZ_any=int(missing.any(1).sum()),missing_NEZ_partial=int((missing.any(1)&~missing.all(1)).sum()),
                 missing_coord_any=int((~np.isfinite(vals[:,3:5])).any(1).sum()),
                 nodes_min=min(nodes),nodes_max=max(nodes),active_node_windows=sum(nodes),
                 step_count=sum(nodes)*15,masked_steps=sum(int((w.node_diff_mask==0).sum()) for w in ws))
        for j,name in enumerate(OMNI_SELECTED_NAMES):
            row['missing_'+name]=int((~np.isfinite(x[:,j])).sum())
            row['windows_missing_'+name]=sum(not np.isfinite(w.global_raw_16[:,j]).all() for w in ws)
        for h in HORIZONS:
            row['cross_%d'%h]=sum(w.utc<t0<=w.utc+timedelta(minutes=h) for w in ws)
        rows.append(row)
        for w in ws:
            k=w.k_idx
            hist=ev.gm_records[k-15:k+1]
            valid=[]
            for sid,v in sorted(hist[-1].items()):
                if not np.isfinite(v[3:5]).all():
                    continue
                ok=np.array([sid in r and np.isfinite(r[sid][:3]).all() for r in hist])
                if (ok[1:]&ok[:-1]).any():
                    valid.append(sid)
            assert valid[:84]==w.active_stations
            enc=encode_window_tensors(w,scaler)
            # Independent forward fill using the latest finite index, with window-start fallback.
            a=x[k-15:k+1]
            idx=np.maximum.accumulate(np.where(np.isfinite(a),np.arange(1,17)[:,None],0),axis=0)
            filled=np.vstack([scaler.global_median,a])[idx,np.arange(5)]
            levels=(filled[1:]-scaler.global_level_mean)/scaler.global_level_std
            delta=(np.diff(a,axis=0)-scaler.global_diff_mean)/scaler.global_diff_std
            expected=np.c_[levels,np.nan_to_num(delta),np.isfinite(a[1:])]
            assert np.array_equal(enc['global_seq'],expected.astype(np.float32))
            for h in HORIZONS:
                truth.append(dict(event_id=i,split=ev.split,utc=str(w.utc),horizon=h,
                       phase='pre_impact' if w.utc<t0 else 'post_impact',n_active_nodes=len(valid[:84]),
                       dyn=enc['n_edges_dynamic'],knn=enc['n_edges_magknn'],change=x[k+h,0]-x[k,0]))
    print("Input hashes, UTC alignment, timing metadata, active station selection and global encoding OK.")
    print("Distinct SuperMAG acknowledgments:",len(headers))
    assert len(headers)==1
    q=pd.DataFrame(rows)
    if write:
        q.to_csv(d/'support_missingness.csv',index=False)
    else:
        pd.testing.assert_frame_equal(q,pd.read_csv(d/'support_missingness.csv'))
    print(q.groupby('split').sum(numeric_only=True).drop(columns=['event_id','nodes_min','nodes_max','record_size_min','record_size_max']).T)
    print("station rows per minute min/max",q.record_size_min.min(),q.record_size_max.max())
    print("distinct common minute lengths",q.common_minutes.value_counts().to_dict())
    pts=pd.read_csv(d/'predictions_delta_all_seeds.csv',float_precision="round_trip")
    k=['event_id','split','utc','horizon','phase','n_active_nodes']
    m=pts.merge(pd.DataFrame(truth),on=k,how="outer",validate="many_to_one",indicator=True)
    assert m._merge.eq('both').all() and m.groupby(k).size().eq(17).all()
    assert np.array_equal(m.n_edges_graph,np.select([m.model.isin(['gnn_dynamic','gnn_shuffled']),m.model.eq('gnn_magknn')],[m.dyn,m.knn],default=0))
    m['err']=m.forecast_delta_nT-m.change
    m['e2']=m.err**2
    m['ae']=abs(m.err)
    keys=['event_id','split','model','seed','horizon','phase']
    z=pd.concat([m,m.assign(phase='all')]).groupby(keys).agg(n=('err','size'),sum_err=('err','sum'),sse=('e2','sum'),sae=('ae','sum')).sort_index()
    ref=pd.read_csv(d/'event_error_sums.csv').set_index(keys).sort_index()
    assert z.index.equals(ref.index)
    np.testing.assert_allclose(z,ref[z.columns],rtol=1e-12,atol=1e-8)
    print(f"All {len(m)} deltas matched to archive UTC, phases, graph sizes. Error sums rebuilt for {len(z)} groups. PASS")

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-source',required=True)
    ap.add_argument('--event-times-csv',required=True)
    ap.add_argument('--release-dir',type=Path,required=True)
    ap.add_argument('--write-support',action='store_true')
    args=ap.parse_args()
    check(args.data_source,args.event_times_csv,args.release_dir,args.write_support)
