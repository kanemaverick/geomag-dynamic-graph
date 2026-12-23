"""检查随包模型预处理。仅在信任归档源码的环境运行，不加载 PyTorch、权重或实测序列。"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
model=parser.parse_args().root/"model"
code=model/"code/exp_gnn_dst/src"
meta=json.loads((model/"final_test/metadata.json").read_text(encoding="utf-8"))
cfg=SimpleNamespace(**meta["config"])
defaults=next(c for c in ast.parse((code/"config.py").read_bytes()).body
              if isinstance(c,ast.ClassDef) and c.name=="ExperimentConfig")
settings={x.target.id:ast.literal_eval(x.value) for x in defaults.body if isinstance(x,ast.AnnAssign)}
if json.loads(json.dumps(settings))!=meta["config"]:
    raise ValueError("当前配置默认值与训练元数据不同")

# 保留原函数体和常量，只选用 NumPy/pandas 预处理及其依赖。无须装 torch。
source=(code/"dataset.py").read_bytes()
tree=ast.parse(source)
names={"NormalizationStats","PreparedData","compute_subsolar_mlon_deg","compute_mlt_sin_cos",
       "haversine_distance_km","build_static_geo_base","prepare_dataset","build_tabular_dst_sw_features"}
body=[]
for node in tree.body:
    if isinstance(node,ast.ImportFrom) and node.module in {"__future__","dataclasses","typing","pathlib"}:
        body.append(node)
    if isinstance(node,ast.Import) and node.names[0].name in {"numpy","pandas","math"}:
        body.append(node)
    if isinstance(node,ast.Assign) and getattr(node.targets[0],"id","").startswith("DIPOLE_POLE_"):
        body.append(node)
    if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
        body.append(node)
context={"__name__":__name__}
exec(compile(ast.Module(body=body,type_ignores=[]),"model/dataset.py","exec"),context)
prepare=context["prepare_dataset"]
ridge=context["build_tabular_dst_sw_features"]

ts=np.arange(np.datetime64("2021-12-01T00"),np.datetime64("2023-02-01T00"),np.timedelta64(1,"h"))
n=len(ts)
rng=np.random.default_rng(20261223)
raw=dict(time=ts,codes=np.array(["AAA","BBB","CCC","DDD"]),
         B=20000+rng.normal(0,80,(n,4,3)),dst=rng.normal(-8,12,n),
         bz=rng.normal(0,4,n),speed=rng.uniform(300,600,n),density=rng.uniform(3,8,n),
         pressure=rng.uniform(.2,5,n))
for key in ("lat","lon","mlat","mlon"):
    raw[key]=np.linspace(-50,50,4)
raw["B"][::109,1,:]=np.nan
raw["pressure"][::127]=np.nan
base=prepare(raw,{},cfg)
keys=["B","dst","bz","speed","density","pressure"]
cutpoints=[0,np.searchsorted(ts,np.datetime64("2022")),np.searchsorted(ts,np.datetime64("2023")),n]
for split,lo,hi in zip(("train","val","test"),cutpoints,cutpoints[1:]):
    ii=base.split_indices[split]
    np.testing.assert_array_equal(ii,np.arange(lo+59,hi-3))
    print(split, ts[ii[0]],ts[ii[-1]],len(ii))
    if split=="train":
        continue
    for t in ii[[0,len(ii)//2,-1]]:
        changed=raw.copy()
        for key in keys:
            changed[key]=raw[key].copy()
            changed[key][t+1:]=1000
        other=prepare(changed,{},cfg)
        for key in ("node_features","global_features","dh_series"):
            np.testing.assert_array_equal(getattr(base,key)[:t+1],getattr(other,key)[:t+1])
        for key in ("glob_mean","glob_std","node_mean","node_std"):
            np.testing.assert_array_equal(getattr(base.stats,key),getattr(other.stats,key))
        x,y,z = ridge(base,np.array([t]),12)
        x2,y2,z2 = ridge(other,np.array([t]),12)
        np.testing.assert_array_equal(x,x2)
        np.testing.assert_array_equal(y,y2)
        np.testing.assert_array_equal(z[0],raw["dst"][t+1:t+4].astype("f4"))
        if np.array_equal(z,z2):
            raise ValueError("扰动没有改变标签")
        # 负对照：发布行当前时次改变应反映在特征中
        changed["dst"][t]+=100
        if np.array_equal(prepare(changed,{},cfg).global_features[t],base.global_features[t]):
            raise ValueError("当前 Dst 的扰动未改变特征")
hole=int(cutpoints[2]+100)
missing=raw["dst"].copy()
missing[hole]=np.nan
probe=prepare(dict(raw,dst=missing),{},cfg)
np.testing.assert_array_equal(probe.split_indices["test"],
                              np.setdiff1d(base.split_indices["test"],np.arange(hole-3,hole+1)))
print("PASS 6 个未来扰动点与当前值负对照，跨年切分、目标缺测无压缩、配置默认值一致。")
print("仅审计 CPU 预处理函数。未执行图、网络前向或训练。")
print("← model/final_test/metadata.json, model/code/exp_gnn_dst/src/{config,dataset}.py")
print("dataset.py SHA-256",hashlib.sha256(source).hexdigest())
