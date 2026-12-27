"""Short technical trial of the frozen network on measured hourly data. No test observations."""
from pathlib import Path
import os,sys,hashlib,time,json,math,ctypes
from datetime import datetime
root=Path(__file__).resolve().parent
os.chdir(root)
dest=root/'deliverables'
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
os.environ['TEMP']=os.environ['TMP']=str(dest/'tmp')
os.environ['MPLBACKEND']='Agg'
os.environ['MPLCONFIGDIR']=str(dest/'tmp')
if os.name=='nt':
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x00004000)
sys.path.insert(0,str(root/'code'))
import numpy as np
import torch
from src.config import ExperimentConfig
from src.dataset import load_hourly_npz,prepare_dataset
from src.train import train_single_model, configure_resources, set_all_seeds, build_neural_model
from src.evaluate import compute_metrics

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def note(msg):
    print(msg,flush=True)
    with (dest/'progress.txt').open('a',encoding='utf-8') as f:print(datetime.now().isoformat(timespec='seconds'),msg,file=f)

def main():
    source=root/'input'/'pilot.npz'
    info=json.loads((root/'input'/'info.json').read_text(encoding='utf-8'))
    assert sha(source)==info['trial_sha256']
    with (dest/'started.json').open('x',encoding='utf-8') as f:
        json.dump({'start':datetime.now().astimezone().isoformat(),'pid':os.getpid(),'sha256':sha(source)},f)
    cfg=ExperimentConfig(epochs=1,num_threads=2)
    configure_resources(cfg.num_threads)
    seed=42
    raw,meta=load_hourly_npz(source)
    assert raw['B'].shape==(17521,68,3)
    assert raw['time'][0]==np.datetime64('2021-01-01T00','h') and raw['time'][-1]==np.datetime64('2023-01-01T00','h')
    # The last timestamp only signals the split boundary. No 2023 observations are included.
    assert all(np.isnan(raw[k][-1]).all() for k in ('B','dst','bz','speed','density','pressure'))
    data=prepare_dataset(raw,meta,cfg)
    tr,va,te=[data.split_indices[k] for k in ['train','val','test']]
    assert len(tr)>8000 and len(va)>8000 and len(te)==0
    assert tr.max()+3<8760 and va.min()-data.isolation_hours+1>=8760 and va.max()+3<17520
    assert tr.max()+3<va.min()-data.isolation_hours+1
    y=data.dst[va[:,None]+np.array([1,2,3])]
    pers=np.repeat(data.dst[va,None],3,axis=1)
    def rmse(a):
        return np.sqrt(np.mean((a.astype('float64')-y.astype('float64'))**2,axis=0))
    p=rmse(pers)
    summary={'nature':'engineering trial only, 2021 training and 2022 validation, no 2023-24 data',
             'seed':seed,'config':cfg.to_dict(),'torch':str(torch.__version__),'station_count':len(data.codes) if hasattr(data,'codes') else len(raw['codes']),
             'n_train':len(tr),'n_val':len(va),'n_test':len(te),'eval_test':False,
             'trial_sha256':info['trial_sha256'],'source_qc_sha256':info['source_qc_sha256'],
             'issue_times_utc':[str(raw['time'][i]) for i in [tr.min(),tr.max(),va.min(),va.max()]],
             'persistence_rmse':p.tolist(),'persistence_mean':float(p.mean()),'models':{}}
    note(f"Prepared 68 stations train={len(tr)} val={len(va)} test={len(te)}")
    for name in ['gnn_dynamic_obs','gnn_static_geo']:
        note('training '+name)
        set_all_seeds(seed)
        initial=build_neural_model(name,data.node_features.shape[-1],data.global_features.shape[-1],cfg).state_dict()
        result=train_single_model(model_name=name,data=data,cfg=cfg,seed=seed,device=torch.device('cpu'),eval_test=False,keep_state_dict=True)
        assert result.test_pred is None and result.best_epoch==1 and result.state_dict and np.isfinite(result.val_pred).all()
        changed=sum(not torch.equal(initial[k],v) for k,v in result.state_dict.items())
        assert changed>0 and all(torch.isfinite(v).all() for v in result.state_dict.values())
        r=rmse(result.val_pred)
        assert np.allclose(r,result.val_rmse_per_h,rtol=2e-5)
        torch.save(result.state_dict,dest/(name+'.pt'))
        np.savez_compressed(dest/(name+'.npz'),idx=va,pred=result.val_pred,target=y,persistence=pers)
        detail={'rmse_h1_h2_h3':r.tolist(),'rmse_mean':float(r.mean()),'seconds':float(result.train_seconds),
                'changed_tensors':changed,'n_params':result.num_params,'epochs':1,'batches':math.ceil(len(tr)/cfg.batch_size),
                'state_sha256':sha(dest/(name+'.pt'))}
        summary['models'][name]=detail
        (dest/(name+'.json')).write_text(json.dumps(detail,indent=2),encoding='utf-8')
        note(f"{name} epoch 1 done, changed tensors={changed}, val RMSE mean {r.mean():.5f}")
    with (dest/'summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2,allow_nan=False)
    note("FINISHED. Pilot only. Test scoring disabled.")
if __name__=="__main__":main()
