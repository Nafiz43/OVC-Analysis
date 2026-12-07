"""Do literature tiers predict overall survival when the articles that use TCGA data are left out?

    python tier_tcga_split.py [--n-null 500]

Article groups: "TCGA" = the text matches --pattern (default: TCGA or "Cancer Genome Atlas"), "other" = the rest.
Tiers are built as in build_tiers.build (sentence co-mentions, links in 2+ articles, the 10 T0 seeds,
ranked by link strength, 10 genes per tier) from all articles, from "other" only and from "TCGA" only.
Each tier panel gets the out-of-fold C-index (survival_cv.Cohort, mRNA + CNA, OS) and an empirical one-sided
p against --n-null random 10-gene panels from the eligible genes that are in no tier panel.
T0 (the seeds) is the same panel in every group. Output: data/tier_tcga_split.csv
"""
import argparse
import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from build_tiers import T0, texts, vocab
from build_tiers import tiers_from_pairs, co_mentions
from survival_cv import DATA, Cohort

ap = argparse.ArgumentParser()
ap.add_argument("--n-null", type=int, default=500)
ap.add_argument("--pattern", default=r"\bTCGA\b|Cancer Genome Atlas")
a = ap.parse_args()

co = Cohort(("mRNA", "CNA"))
genes = frozenset(co.eligible(sorted(vocab(("mRNA", "CNA")))))      # as tier_variants.py
T = texts()
is_tcga = np.array([bool(re.search(a.pattern, t, re.I)) for t in T])
groups = {"all": T, "other": tuple(t for t, f in zip(T, is_tcga) if not f), "TCGA": tuple(t for t, f in zip(T, is_tcga) if f)}
print({k: len(v) for k, v in groups.items()})
tiers = {g: tiers_from_pairs(co_mentions(ts, genes, "sentence"), T0, 2, "strength", 10, 3)[0] for g, ts in groups.items()}
for g, t in tiers.items():
    print(g, {k: v for k, v in t.items()})
panels = sorted({tuple(v) for t in tiers.values() for v in t.values()})
used = set().union(*map(set, panels))
pool = [g for g in co.universe() if g not in used]
rng = np.random.default_rng(0)
draws = [list(rng.choice(pool, 10, replace=False)) for _ in range(a.n_null)]
C = Parallel(n_jobs=-1)(delayed(co.cv_c)(list(p)) for p in panels + [tuple(d) for d in draws])
score, null = dict(zip(panels, C[:len(panels)])), np.array(C[len(panels):])
rows = []
for g, t in tiers.items():
    for k, v in t.items():
        c = score[tuple(v)]
        rows.append({"group": g, "articles": len(groups[g]), "tier": k, "genes": " ".join(v), "C": c,
                     "null_median": np.median(null), "p": ((null >= c).sum() + 1) / (len(null) + 1)})
df = pd.DataFrame(rows)
df.to_csv(DATA / "tier_tcga_split.csv", index=False)
print(f"null: {len(null)} random 10-gene panels, median {np.median(null):.4f}, 95th pct {np.quantile(null, .95):.4f}")
print(df.drop(columns="genes").round(4).to_string(index=False))
