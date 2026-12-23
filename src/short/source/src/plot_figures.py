"""A single vector and 300-dpi figure for paired, held-out event contrasts."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

def plot_event_diff_figure(event_diff_csv, bootstrap_csv, out_pdf, out_png):
    def load(path):
        x = pd.read_csv(path, keep_default_na=False)
        return x[(x.split=="test") & (x.phase=="all")]
    ed = load(event_diff_csv)
    bt = load(bootstrap_csv)
    bt = bt[bt.comparison=="dynamic_minus_identity"].set_index("horizon")
    cols = [c for c in ed if c.startswith("diff_dyn_minus_id_s")]
    assert len(cols)==3 and len(ed)==33
    navy, slate, teal, clay = "#142C42", "#516679", "#047C78", "#BE511F"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":navy,
                         "axes.labelcolor":slate,"xtick.color":slate,"ytick.color":navy,
                         "pdf.fonttype":42,"axes.unicode_minus":True})
    fig, axs = plt.subplots(1,3,figsize=(12,6.8))
    fig.subplots_adjust(left=.175,right=.948,bottom=.16,top=.772,wspace=.32)
    fig.text(.02,.93,"SYM-H forecast error by pressure event",size=18,weight="bold")
    fig.text(.02,.882,"Dynamic correlation graph minus identity graph   /   ΔRMSE in nT",size=12)
    fig.text(.975,.93,"SuperMAG + OMNI",ha="right",weight="bold",size=11)
    fig.text(.975,.882,"11 held-out events   ·   335 issue times   ·   3 seeds",color=slate,ha="right")
    yy = np.arange(11)[::-1]
    for col, (ax,h) in enumerate(zip(axs,(5,10,15))):
        ev=ed[ed.horizon==h].sort_values("event_id")
        b=bt.loc[h]
        assert list(ev.event_id)==list(range(27,38))
        dif=ev.diff_dyn_minus_id.values
        assert np.isclose(dif.mean(),b.equal_weight_mean_diff)
        assert np.allclose(ev[cols].mean(axis=1),dif)
        lo,hi=b.boot_ci_low_95,b.boot_ci_high_95
        ax.set_xlim(-4.25,4.25)
        ax.set_ylim(-2.2,10.55)
        ax.set_yticks(list(yy)+[-1.45])
        labels=[f"E{r.event_id}    {r.year}    {r.kind:>3s}    {r.n_samples}" for r in ev.itertuples()]
        ax.set_yticklabels(labels+["Mean   ·   95% CI"] if col==0 else [],family="DejaVu Sans Mono",fontsize=9.6)
        ax.tick_params(axis="both",length=0,pad=5)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y in yy[::2]:
            ax.axhspan(y-.49,y+.49,color="#F1F5F7",zorder=-3)
        ax.grid(axis="x",color="#D4DFE5",linewidth=.6,zorder=-1)
        ax.axvline(0,color=navy,lw=1,zorder=0)
        ax.barh(yy,dif,height=.55,color=[teal if d<0 else clay for d in dif],zorder=2)
        for j,c in enumerate(cols):
            ax.scatter(ev[c],yy+.14*(j-1),facecolor="white",edgecolor=navy,lw=.8,s=16,zorder=3)
        for y,v in zip(yy,dif):
            ax.text(1.02,y,f"{v:+.2f}",transform=ax.get_yaxis_transform(),va="center",
                    color=teal if v<0 else clay,family="DejaVu Sans Mono",fontsize=9.4)
        ax.axhline(-.68,color="#94A8B6",lw=.8)
        m=b.equal_weight_mean_diff
        ax.errorbar(m,-1.45,xerr=[[m-lo],[hi-m]],fmt="D",color=navy,capsize=4,lw=1.7,ms=5)
        ax.text(1.02,-1.45,f"{m:+.2f}",transform=ax.get_yaxis_transform(),va="center",
                family="DejaVu Sans Mono",weight="bold",fontsize=9.4)
        ax.text(0,1.037,f"+{h} min",transform=ax.transAxes,weight="bold",size=13)
        ax.text(1.16,1.037,f"{int(b.n_improved)}/11 lower",transform=ax.transAxes,ha="right",color=slate)
        ax.text(.54,-.108,f"Mean {m:+.2f}   [{lo:+.2f}, {hi:+.2f}]",transform=ax.transAxes,
                weight="bold",ha="center",size=10)
    fig.text(.02,.795,"Event    Year   Type    n",color=slate)
    handles=[Line2D([],[],color=c,lw=6) for c in (teal,clay)]
    handles.append(Line2D([],[],ls="none",marker="o",mec=navy,mfc="white",ms=5))
    fig.legend(handles,["Dynamic lower","Identity lower","Single seed"],loc="lower left",
               bbox_to_anchor=(.012,.017),ncol=3,frameon=False,handlelength=1.2,columnspacing=1.8)
    fig.text(.978,.034,"Bars average seeds. Intervals resample whole events with equal weight.",ha="right",color=slate,size=9.5)
    for path in (out_pdf,out_png):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out_pdf,metadata={"CreationDate":None})
    fig.savefig(out_png,dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for arg in ("event-diff-csv","bootstrap-csv","out-pdf","out-png"):
        parser.add_argument("--"+arg,required=True)
    plot_event_diff_figure(**vars(parser.parse_args()))
