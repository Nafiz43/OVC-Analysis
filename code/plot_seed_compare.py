#!/usr/bin/env python3
"""Plot shortest-path tiers vs all-path walk profiles over split years.

    python plot_seed_compare.py out_2019/temporal_seed_compare.csv out_2020/... --out fig.png

Input: the temporal_seed_compare.csv files of temporal_link_validation.py --seeds ... --seed-compare N,
one per split year. Writes a figure (AUC per split, and the mean over splits) and prints the table.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("csv", nargs="+", type=Path)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

df = pd.concat(pd.read_csv(f) for f in a.csv)
for c in ("tier", "walk", "structure"):
    df[f"{c}_auc"] = df.popularity_auc + df[f"{c}_gain"]
t = df.groupby(["kind", "split"])[["popularity_auc", "tier_auc", "walk_auc", "structure_auc"]].mean().reset_index()
mean = t.groupby("kind")[["popularity_auc", "tier_auc", "walk_auc", "structure_auc"]].mean()
wins = t.assign(win=t.walk_auc > t.tier_auc).groupby("kind").win.sum()
print(t.round(4).to_string(index=False))
print("\nmean over splits\n", mean.round(4).to_string())
print("\nsplits where walks beat tiers\n", wins.to_string())

color = {"hand": "#c92a2a", "popular": "#2b8a3e", "random": "#868e96"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
ref = t[t.kind == "hand"]
ax[0].plot(ref.split, ref.popularity_auc, "k:", label="popularity only")
ax[0].plot(ref.split, ref.structure_auc, "k-", lw=1, label="popularity + structure")
for kind, g in t.groupby("kind"):
    ax[0].plot(g.split, g.tier_auc, "--o", color=color[kind], ms=4, label=f"{kind} seeds: tiers (shortest path)")
    ax[0].plot(g.split, g.walk_auc, "-s", color=color[kind], ms=4, label=f"{kind} seeds: all paths (walks)")
ax[0].set_xticks(sorted(t.split.unique()))
ax[0].set_xlabel("trained on papers up to this year, predicts links after it")
ax[0].set_ylabel("AUC (5-fold, out of fold)")
ax[0].set_title("Predicting new gene links: tiers vs all paths to the seeds")
ax[0].legend(fontsize=7, frameon=False, ncol=2)
kinds = ["hand", "popular", "random"]
x = range(len(kinds))
for off, col, lab, hatch in ((-0.27, "popularity_auc", "popularity only", ""), (-0.09, "tier_auc", "+ tiers", "//"),
                             (0.09, "walk_auc", "+ all paths", ""), (0.27, "structure_auc", "+ structure", "..")):
    v = [mean.loc[k, col] for k in kinds]
    ax[1].bar([i + off for i in x], v, width=0.18, label=lab, hatch=hatch,
              color=[color[k] for k in kinds] if col in ("tier_auc", "walk_auc") else "#dee2e6",
              alpha=0.55 if col == "tier_auc" else 1, edgecolor="black", lw=0.5)
    for i, val in zip(x, v):
        ax[1].text(i + off, val + 0.002, f"{val:.3f}", ha="center", fontsize=6.5, rotation=90)
ax[1].set_xticks(list(x), [f"{k} seeds" for k in kinds])
ax[1].set_ylim(0.78, 0.93)
ax[1].set_ylabel(f"mean AUC over {t.split.nunique()} splits ({t.split.min()} to {t.split.max()})")
ax[1].set_title("Average over the splits")
ax[1].legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(a.out, dpi=160)
print("->", a.out)
