#!/usr/bin/env python3
"""Balance of the matched comparison in the frozen shortlists (round 33 amendment; no model fit).

    python shortlist_balance.py      -> ../results/shortlist_support/balance.csv

Reads frozen_<cohort>.csv. z0..z5 are log1p(article count), log1p(degree) and log1p(articles in the last two years),
smaller and larger gene, divided by their SD over all candidate pairs, so a difference of means is a standardised difference.
Controls are averaged within each pick first, as in the matched test. Prior pair mentions were matched exactly.
"""
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent / "../results/shortlist_support"
NAMES = ["articles, smaller gene", "articles, larger gene", "degree, smaller gene", "degree, larger gene",
         "recent articles, smaller gene", "recent articles, larger gene", "prior pair mentions"]
rows = []
for cohort in ("gse9891", "tcga"):
    df = pd.read_csv(D / f"frozen_{cohort}.csv")
    allp, c = df[df.list == "neighbours"], df[df.list == "matched"]
    t = allp[allp["rank"].isin(c.match_of)]
    cm = c.groupby("match_of")[[f"z{q}" for q in range(6)] + ["prior_articles"]].mean()
    for q, name in enumerate(NAMES):
        col = f"z{q}" if q < 6 else "prior_articles"
        rows.append({"cohort": cohort, "variable": name, "all_picks": allp[col].mean(), "matched_picks": t[col].mean(),
                     "controls": cm[col].mean(), "std_difference": t[col].mean() - cm[col].mean() if q < 6 else float("nan"),
                     "n_picks": len(t), "n_controls": len(c)})
out = pd.DataFrame(rows).round(3)
out.to_csv(D / "balance.csv", index=False)
print(out.to_string(index=False))
