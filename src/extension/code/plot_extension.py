"""Publication figure from fixed ensemble tables. No model or hourly inputs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

CASES=["full_2324","masked_2324","year_2025"]
names=["Full 2023–24","Masked 2023–24","2025"]
ink,blue,red,teal="#192e3c","#2559a4","#b64a24","#007c70"
models={"nograph_station_gru":"Station GRU", "gnn_identity":"Identity", "gnn_static_geo":"Static geographic",
        "gnn_dynamic_perm":"Permuted", "gnn_dynamic_obs":"Observed positive",
        "gnn_absolute":"Absolute", "gnn_signed":"Signed"}


def render(tables,out):
    scores=pd.read_csv(tables/"overview.csv").set_index("model")
    ci=pd.read_csv(tables/"bootstrap.csv").query("horizon=='mean3'")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"pdf.fonttype":42,"text.color":ink,
          "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#c9d2db",
          "xtick.color":ink,"ytick.color":ink})
    fig=plt.figure(figsize=(11.4,5.05))
    a=fig.add_axes([.158,.215,.298,.637])
    b=fig.add_axes([.649,.215,.325,.637])
    for ax in (a,b):
        ax.axvline(0,color="#668191",linewidth=1,linestyle="--")
        ax.tick_params(length=0,pad=5)
        ax.grid(axis="x",lw=.6,color="#e1e9ec")
        ax.set_axisbelow(True)
        ax.set_xlabel("Difference in mean RMSE (nT)",labelpad=9)
    def interval(ax,r,y,c):
        ax.hlines(y,r.lo95,r.hi95,lw=1.65,color=c)
        ax.scatter(r.delta_nT,y,s=37,facecolor=c,edgecolor="white",linewidth=.7,zorder=4)
    for i,m in enumerate(models):
        row=ci[(ci.model_a==m)&(ci.kind=="mask_minus_full")].iloc[0]
        assert abs(row.delta_nT-scores.loc[m,"mask_minus_full"])<1e-8
        interval(a,row,i,blue)
    a.set_yticks(np.arange(7),list(models.values()))
    a.set_ylim(6.55,-.55)
    a.margins(x=.09)
    yloc=[]
    for j,k in enumerate(["primary","mechanism"]):
        for i,c in enumerate(CASES):
            y=j*4.8+i
            row=ci[(ci.kind==k)&(ci.case_a==c)].iloc[0]
            interval(b,row,y,red if j else teal)
            yloc.append(y)
        b.text(0,j*4.8-.86,["Observed positive − identity","Signed − absolute"][j],
               transform=b.get_yaxis_transform(),ha="left",fontsize=9.4,weight="bold",color=red if j else teal,
               bbox=dict(facecolor="white",edgecolor="none",pad=1))
    b.set_yticks(yloc,names*2)
    b.set_ylim(7.4,-1.46)
    b.margins(x=.09)
    fig.text(.026,.943,"a    Station masking in 2023–24",weight="bold",fontsize=12)
    fig.text(.513,.943,"b    Paired graph contrasts",weight="bold",fontsize=12)
    fig.text(.026,.891,"15-station mask minus original availability",fontsize=9.5)
    fig.text(.513,.891,"Negative values favor the first graph in each pair",fontsize=9.5)
    fig.text(.026,.035,"Three-seed ensemble   /   Mean of 1, 2 and 3 h RMSE   /   Paired 95% intervals from 2,000 draws of 48 h blocks",
             fontsize=9,color="#355369")
    out.mkdir(parents=True,exist_ok=True)
    for ext in ["pdf","png"]:
        fig.savefig(out/f"station_mask_and_sign.{ext}",dpi=350,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=Path("outputs/tables"))
    p.add_argument("--dest",type=Path,default=Path("outputs/figures"))
    a=p.parse_args()
    render(a.tables,a.dest)
