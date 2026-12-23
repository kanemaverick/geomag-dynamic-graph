"""Render a corrected publication figure from frozen ensembles, with every panel at hour end."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import compute_dynamic_corr_adj_batch
from src.train import configure_resources


def drivers(data, dates):
    with np.load(data, allow_pickle=False) as z:
        time = pd.to_datetime(z["time"], utc=True)
        ix = time.get_indexer(dates - pd.Timedelta(hours=1))
        assert np.all(ix >= 12) and np.all(np.diff(ix) == 1)
        bz = z["bz"][ix]
        b = z["B"][ix[0]-12:ix[-1]+1, :, :2].copy()
    dh = np.diff(np.sqrt(np.square(b).sum(axis=2)), axis=0).astype(np.float32)
    w = torch.from_numpy(dh).unfold(0, 12, 1).transpose(1, 2)
    adj, mask = compute_dynamic_corr_adj_batch(w, min_overlap=10, corr_threshold=0.7)
    n = mask.sum(dim=1)
    return bz, ((adj > 0).sum(dim=(1, 2)) / (n * (n-1))).numpy()


def plot(data, aligned, out):
    configure_resources(2)
    f = pd.read_csv(aligned)
    f.index = pd.to_datetime(f.valid_end_utc, utc=True)
    f = f.loc["2024-05-09 00:00":"2024-05-15 00:00"]
    assert len(f) == 145
    t = f.index
    bz, density = drivers(data, t)
    k = f.obs_nT.idxmin()
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9.5, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.edgecolor":"#c0cdd1",
                         "xtick.color":"#314654", "ytick.color":"#314654"})
    fig, (a, b, c, d) = plt.subplots(4, 1, sharex=True, figsize=(10, 8),
        gridspec_kw={"height_ratios":[2.2, 2.2, 1.15, 1.15]})
    fig.subplots_adjust(left=.085, right=.975, top=.94, bottom=.09, hspace=.48)
    ink, blue, orange, teal = "#182933", "#2258a2", "#bc571b", "#008376"
    for ax, title in zip((a,b,c,d), ("a    Forecasts at 3 h", "b    Dynamic graph forecasts",
                                    "c    Solar wind", "d    Station network")):
        ax.set_title(title, loc="left", weight="bold", fontsize=10.5, color=ink)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(color="#e2e8ed", linewidth=.7)
        ax.axvline(k, lw=.95, color="#758a97", ls=":", zorder=2)
    for ax in (a,b):
        ax.plot(t, f.obs_nT, color=ink, lw=1.7, label="Observed", zorder=5)
        ax.set(ylim=(-455, 90), yticks=[-400,-300,-200,-100,0], ylabel="Dst (nT)")
        ax.plot(k, f.loc[k,"obs_nT"], "o", ms=4, color=ink, zorder=7)
    for m, name, color, ls in [("persistence","Persistence","#8595a1","--"),
                               ("nograph_station_gru","Station GRU",teal,"-"),
                               ("gnn_static_geo","Static",orange,"-."),
                               ("gnn_dynamic_obs","Dynamic",blue,"-")]:
        a.plot(t, f[m+"_h3_nT"], color=color, ls=ls, lw=1.45, label=name)
    a.annotate("−406 nT   ·   11 May, 03 UTC", xy=(k, f.loc[k,"obs_nT"]), xytext=(52, 6),
               textcoords="offset points", color=ink, fontsize=9, va="center",
               arrowprops={"arrowstyle":"-", "lw":.7, "color":ink})
    for h, color, ls in [(1,teal,"-"), (2,orange,"--"), (3,blue,"-")]:
        b.plot(t, f[f"gnn_dynamic_obs_h{h}_nT"], color=color, ls=ls, lw=1.45, label=f"{h} h")
    for ax in (a,b):
        ax.legend(loc="lower right", bbox_to_anchor=(1.01,1.01), ncol=5, frameon=False,
                  borderaxespad=0, columnspacing=1.35, fontsize=9)
    c.plot(t, bz, color=blue, lw=1.3)
    c.axhline(0, lw=.7, color=ink)
    c.set_ylabel("GSM $B_z$ (nT)")
    d.plot(t, 100*density, color=orange, lw=1.35)
    d.set_ylabel("Edges (%)")
    d.set_ylim(bottom=0)
    d.set_xlim(t[0],t[-1])
    d.xaxis.set_major_locator(mdates.DayLocator())
    d.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    d.set_xlabel("Hour ending in UTC, May 2024", labelpad=9)
    out.mkdir(exist_ok=True, parents=True)
    for ext in ("pdf","png"):
        fig.savefig(out / f"fig2_may2024_storm.{ext}", dpi=350)
    plt.close(fig)
    print(f"{len(f)} hourly endpoints, {t[0]} to {t[-1]}. Dst min {f.obs_nT.min()} nT at {k}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("aligned", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    plot(args.data, args.aligned, args.out)
