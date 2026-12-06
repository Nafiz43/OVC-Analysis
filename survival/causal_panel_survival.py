"""Do the genes of the causal network predict an outcome better than random gene panels?

    python causal_panel_survival.py --edges ../results/causal_network/causal_edges.csv --sign activates [--target os] [--n 200]

Panel: every gene on an edge with the given sign. Null: --n random panels of the same size from all
eligible genes, and --n panels matched on mRNA SD deciles. Same CV for all (survival_cv.Cohort,
mRNA + CNA, clinical covariates unpenalized). Reports the empirical one-sided p (panel vs null).
Also scores the panels of the other signs, all edges, and other --extra-targets against clinical only.
Output: data/causal_panel_<sign>_<target>.csv
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from survival_cv import DATA, Cohort

ap = argparse.ArgumentParser()
ap.add_argument("--edges", required=True)
ap.add_argument("--sign", default="activates")
ap.add_argument("--target", default="os")
ap.add_argument("--extra-targets", default="pfs,dss")
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()

E = pd.read_csv(a.edges)
genes = lambda e: sorted(set(e.source) | set(e.target))
co = Cohort(("mRNA", "CNA"), clinical=True, target=a.target)
panel = co.eligible(genes(E[E.sign == a.sign]))
pool = np.array(co.universe())
sd = co.omics[0][0][pool].fillna(0.0).std()
q = pd.qcut(sd.rank(method="first"), 10, labels=False)
by = {d: pool[(q == d).to_numpy()] for d in range(10)}
mix = np.bincount(q[panel].to_numpy(), minlength=10)
rng = np.random.default_rng(7)
sets = [("random", list(rng.choice(pool, len(panel), replace=False))) for _ in range(a.n)]
sets += [("random, SD-matched", [g for d, c in enumerate(mix) if c for g in rng.choice(by[d], c, replace=False)]) for _ in range(a.n)]
others = {f"{s} edges": co.eligible(genes(E[E.sign == s])) for s in E.sign.unique() if s != a.sign}
others["all edges"] = co.eligible(genes(E))
sets += [(a.sign + " edges", panel), ("clinical only", [])] + list(others.items())
C = Parallel(n_jobs=-1)(delayed(co.cv_c)(s, True) for _, s in sets)
df = pd.DataFrame({"set": [k for k, _ in sets], "size": [len(s) for _, s in sets], "score": C})
df.to_csv(DATA / f"causal_panel_{a.sign}_{a.target}.csv", index=False)

c = dict(zip(df.set, df.score))
print(f"target {a.target}: {a.sign} panel {len(panel)} genes, C {c[a.sign + ' edges']:.4f}; clinical only {c['clinical only']:.4f}")
for k in ("random", "random, SD-matched"):
    s = df[df.set == k].score
    p = (1 + (s >= c[a.sign + " edges"]).sum()) / (1 + len(s))
    print(f"{k:>20}: median {s.median():.4f}, 95th pct {s.quantile(.95):.4f}; panel > null: p = {p:.3f}")
for k, g in others.items():
    print(f"{k:>20}: {len(g)} genes, C {c[k]:.4f}")
for t in filter(None, a.extra_targets.split(",")):
    ct = Cohort(("mRNA", "CNA"), clinical=True, target=t)
    print(f"target {t}: {a.sign} panel C {ct.cv_c(ct.eligible(panel), True):.4f}; clinical only {ct.cv_c([], True):.4f}")
