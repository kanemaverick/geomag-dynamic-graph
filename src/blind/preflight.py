"""Dry run of causal guards with a training subset only. No fitted-model evaluation."""
from predict import *
from prep import fit_stats,STATIC


def main():
    configure_resources(1)
    with np.load(DATA,allow_pickle=False) as z:
        raw={k:z[k] for k in STATIC}
        for key in ("time","B","dst",*GLOBAL[1:]):
            raw[key]=z[key][:len(GRID)].copy()
    assert raw["time"][-1]<np.datetime64("2022-01-01")
    arrange(raw,0)
    norm=fit_stats(raw)
    norm["center"]=float(raw["dst"].mean()) if BLIND else 0.
    scale=float(raw["dst"].std()) if BLIND else 1.
    data=build(raw,norm,scale,{"test":(0,len(GRID))},origin=0)
    ix=data.split_indices["test"]
    alt,ready,alt_elig=altered_data(raw,data,norm,scale,ix)
    assert check_pairwise(raw,data,ix)==27336
    for name in MODELS[2:]:
        net=build_neural_model(name,12,14,CFG).eval()
        ans=[]
        for p in [data,alt]:
            p.split_indices["test"]=ix[:8]
            prv=VectorizedBatchProvider(p,CFG,torch.device("cpu"))
            ans.append(predict_neural(net,name,prv,"test",CFG,42)[0])
        np.testing.assert_array_equal(*ans)
    print("TRAIN_ONLY_GUARDS_OK",BLIND,len(ix))


if __name__=="__main__":
    main()
