"""Do genes near the seeds (distance rings) predict an outcome better than random genes?

    python ring_vs_random.py --target subtype [--n 200] [--size 30]

Draws --n random panels of --size genes from the eligible genes of distance rings T1-T3 around the
default seeds, --n random panels from all eligible genes, and --n panels matched on mRNA standard
deviation (same mix of SD deciles as each ring panel). Same CV for all (survival_cv.Cohort, clinical
covariates unpenalized). Reports the medians and one-sided Mann-Whitney p values.
Output: data/ring_vs_random_<target>.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kruskal, mannwhitneyu

import build_tiers as bt
from survival_cv import DATA, HERE, Cohort

sys.path.insert(0, str(HERE.parent / "code"))
from build_gene_tiers import link_graph, shells  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="subtype")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--size", type=int, default=30)
ap.add_argument("--exclude-top", type=int, default=0, help="H7c: drop the N genes with the highest Kruskal-Wallis H (mRNA vs target) from both pools")
a = ap.parse_args()

co = Cohort(("mRNA", "CNA"), clinical=True, target=a.target)
adj = link_graph(bt.pairs("sentence", False, bt.vocab(("mRNA", "CNA"))), 2)
rings = shells(adj, bt.T0, 3)
ring = np.array(co.eligible(sorted(set().union(*rings[1:4]))))
pool = np.array(co.universe())
M = co.omics[0][0][pool].fillna(0.0)
if a.exclude_top:   # H7c
    H = pd.Series([kruskal(*[M[g][co.y == k] for k in np.unique(co.y)]).statistic for g in pool], index=pool)
    top = set(H.nlargest(a.exclude_top).index)
    print(f"H7c: removed {a.exclude_top} top-H genes ({len(top & set(ring))} of {len(ring)} ring genes)")
    ring, pool = np.array([g for g in ring if g not in top]), np.array([g for g in pool if g not in top])
    M = M[pool]
# H7d: connectivity = mean |r| with 2,000 reference genes (seed 0), as S5
A = ((M - M.mean()) / M.std()).fillna(0.0).to_numpy(np.float32)
ref = np.random.default_rng(0).choice(A.shape[1], 2000, replace=False)
conn = pd.Series(np.abs(A.T @ A[:, ref] / (len(A) - 1)).mean(1), index=pool)
rng = np.random.default_rng(7)
bins = {}
for name, v in (("SD", M.std()), ("connectivity", conn)):
    q = pd.qcut(v.rank(method="first"), 10 if name == "SD" else 5, labels=False)
    bins[name] = (q, {d: pool[(q == d).to_numpy()] for d in range(q.max() + 1)})
print(f"connectivity median: ring {conn[ring].median():.3f} vs pool {conn.median():.3f}")
sets = {"rings T1-T3": [], "random": [], "random, SD-matched": [], "random, connectivity-matched": []}
for _ in range(a.n):
    r = rng.choice(ring, a.size, replace=False)
    sets["rings T1-T3"].append(list(r))
    sets["random"].append(list(rng.choice(pool, a.size, replace=False)))
    for name, (q, by) in bins.items():
        mix = np.bincount(q[r].to_numpy(), minlength=len(by))
        sets[f"random, {name}-matched"].append([g for d, c in enumerate(mix) if c for g in rng.choice(by[d], c, replace=False)])
jobs = [(k, s) for k, v in sets.items() for s in v]
C = Parallel(n_jobs=-1)(delayed(co.cv_c)(s, True) for _, s in jobs)
df = pd.DataFrame({"set": [k for k, _ in jobs], "score": C})
df.to_csv(DATA / f"ring_vs_random_{a.target}{f'_excl{a.exclude_top}' if a.exclude_top else ''}.csv", index=False)
ringc = df[df.set == "rings T1-T3"].score
print(f"target {a.target}: {len(ring)} eligible ring genes, {len(pool)} eligible genes; clinical only {co.cv_c([], True):.4f}")
for k in sets:
    s = df[df.set == k].score
    p = mannwhitneyu(ringc, s, alternative="greater").pvalue if k != "rings T1-T3" else np.nan
    print(f"{k:>20}: median {s.median():.4f}  (IQR {s.quantile(.25):.4f}-{s.quantile(.75):.4f})  rings > this: p = {p:.2g}")
