"""Render the seven recorded validation points and all 24 MLT hours without clipping."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42,
    "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#9fafb9",
    "xtick.color":"#334755", "ytick.color":"#334755", "text.color":"#182933"})
ink,blue,orange,teal = "#182933","#2258a2","#bc571b","#008376"


def save(fig,out,name):
    for ext in ["pdf","png"]:
        fig.savefig(out/(name+"."+ext), dpi=340, bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


def trajectory(tsv,out):
    f = pd.read_csv(tsv,sep="\t",comment="#")
    assert list(f.iteration)==list(range(7))
    fig,ax = plt.subplots(figsize=(10.5,3.6))
    ax.plot(f.iteration, f.metric.cummin(), color=blue, lw=1.5,label="Best retained score")
    for status,mark,c in (("baseline","o",ink),("keep","o",teal),("discard","X",orange)):
        r=f[f.status==status]
        ax.scatter(r.iteration,r.metric,s=58,marker=mark,color=c,edgecolor="white",linewidth=.7,
                   label=status.capitalize(),zorder=5)
    for i,y in enumerate(f.metric):
        ax.annotate(f"{y:.5f}",(i,y),xytext=(14 if i==2 else 0,10),textcoords="offset points",ha="center",
                    fontsize=9.5,weight="bold",bbox=dict(facecolor="white",edgecolor="none",pad=.2))
    ax.set_xticks(f.iteration, ["0   Baseline","1   RMSE loss","2   Optimizer &\nregularization",
        "3   Message gate","4   Temporal\nconvolution","5   Self-loop 0.25","6   Width 32"])
    ax.tick_params(length=0,pad=6)
    ax.set_ylim(4.95,5.018)
    ax.set_ylabel("Mean of 1–3 h RMSE (nT)")
    ax.grid(axis="y",color="#e0e7eb",lw=.75)
    ax.set_axisbelow(True)
    ax.set_title("2022 validation   ·   Seed 42",loc="left",weight="bold",pad=14)
    ax.legend(loc="lower right",bbox_to_anchor=(1,1.01),frameon=False,ncol=4,columnspacing=1.1)
    save(fig,out,"fig4_autoresearch_trajectory")


def explain(path,out):
    g=pd.read_csv(path/"mlat_mlt_grid_attention.csv")
    f=pd.read_csv(path/"region_enrichment_summary.csv").set_index("group")
    o=pd.read_csv(path/"occlusion_per_timestamp.csv").groupby("event_id").mean(numeric_only=True)
    assert len(o)==49 and len(g)==72
    fig=plt.figure(figsize=(13.4,4.05))
    a=fig.add_axes([.035,.234,.235,.619],projection="polar")
    a.set_theta_zero_location("S")
    a.set_theta_direction(1)
    a.set_xlim(0,2*np.pi)
    a.set_ylim(0,90)
    a.grid(False)
    lim=np.nanmax(np.abs(g.diff_storm_minus_ctrl_excess))*100
    cmap=plt.get_cmap("RdBu_r")
    norm=colors.Normalize(-lim,lim)
    for r in g.itertuples():
        v=100*r.diff_storm_minus_ctrl_excess
        a.bar(np.pi*r.mlt_lo/12,r.abs_mlat_hi-r.abs_mlat_lo,bottom=90-r.abs_mlat_hi,
              width=np.pi*(r.mlt_hi-r.mlt_lo)/12,align="edge",
              color=cmap(norm(v)) if np.isfinite(v) else "#cdcdcd",edgecolor="white",lw=.35)
    a.set_xticks(np.arange(4)*np.pi/2,["00 MLT","06","12","18"])
    a.set_yticks([15,25,50,70],["75°","65°","40°","20°"],fontsize=7)
    a.set_rlabel_position(145)
    for lab in a.get_yticklabels():
        lab.set_bbox(dict(facecolor="white",alpha=.68,edgecolor="none",pad=.35))
    for rad in [15,25]:
        a.plot(np.linspace(0,2*np.pi,361),np.full(361,rad),ls="--",lw=.8,color=ink)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.065,.083,.177,.025]),
                    orientation="horizontal")
    cb.ax.tick_params(labelsize=8,length=2)
    cb.set_label("Excess attention per station (pp)",fontsize=9)
    b=fig.add_axes([.386,.22,.239,.66])
    names=["auroral_65_75","auroral_nightside","nightside_18_06","dayside_06_18","low_mid_lt50"]
    s=f.loc[names]
    y=np.arange(len(s))
    x=s.paired_diff_excess_mean*100
    b.axvline(0,lw=.9,ls=":",color=ink)
    b.errorbar(x,y,xerr=[x-s.paired_diff_excess_ci95_lo*100,s.paired_diff_excess_ci95_hi*100-x],
               fmt="o",color=blue,lw=1.6,capsize=4,ms=5)
    b.set_yticks(y,["65–75°","65–75° at night","Night","Day","Below 50°"])
    b.set_ylim(4.45,-.45)
    b.set_xlabel("Storm minus quiet excess (pp)\nPaired 95% interval",labelpad=7)
    b.set_xticks([-4,-2,0,2,4])
    c=fig.add_axes([.707,.22,.265,.66])
    s=o[["top1_shift_nT","all_valid_mean_shift_nT","bottom1_shift_nT"]]
    c.bar(np.arange(3),s.mean(),width=.61,color=[orange,blue,teal],yerr=s.sem(),capsize=4)
    c.set_xticks([0,1,2],["Highest\nattention","All valid\nmean","Lowest\nattention"])
    c.set_ylabel("Mean absolute forecast shift (nT)",labelpad=8)
    c.set_ylim(0,1.14)
    for j,(x,err) in enumerate(zip(s.mean(),s.sem())):
        c.text(j,x+err+.04,f"{x:.3f}",ha="center",weight="bold")
    for ax in (b,c):
        ax.grid(axis="y",color="#e0e7eb",lw=.75)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    for left,label in [(.028,"a    Station readout by |MLAT| and MLT"),(.32,"b    Regional contrast across 49 pairs"),
                        (.675,"c    Single-station occlusion, mean ± SE")]:
        fig.text(left,.99,label,fontsize=10.5,weight="bold")
    save(fig,out,"fig_readout_attention_polar_and_occlusion")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ["tsv","interpretation","out"]:
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    trajectory(a.tsv,a.out)
    explain(a.interpretation,a.out)
