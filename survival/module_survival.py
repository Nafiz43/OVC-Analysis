"""Do gene modules predict overall survival on top of the clinical model?

    python module_survival.py --modules data/modules_corpus4011/gene_modules.json [--n-null 100] [--target pfs]

Each module becomes one feature, its activity score: the mean z-scored mRNA of its genes
(z-scores over all patients; no outcome is used). The model is Cox with the clinical covariates
(unpenalized) plus the score, with the same 5-fold x 5-repeat out-of-fold C-index as the other
survival tests. Baseline: --n-null random gene sets of the same size, drawn from the eligible
genes and scored the same way; p = share of random sets with a C as high or higher, BH over modules.
Output: <modules stem>_survival.csv and a printed table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import false_discovery_control

from survival_cv import Cohort


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modules", type=Path, required=True)
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--target", default="os", help="os, pfs, dss (C-index), platinum, subtype (ROC AUC)")
    a = ap.parse_args()

    co = Cohort(("mRNA", "CNA"), clinical=True, target=a.target)
    mrna = co.omics[0][0]
    pool = co.universe()
    Z = (mrna[pool] - mrna[pool].mean()) / mrna[pool].std()
    clin = co.clin.to_numpy()
    nf = clin.shape[1]
    cv = lambda genes: float(np.mean(co.cv_matrix(np.c_[Z[genes].mean(axis=1).to_numpy(), clin], nf)))

    mods = {m: co.eligible(g) for m, g in json.loads(a.modules.read_text()).items()}
    mods = {m: g for m, g in mods.items() if len(g) >= 3}
    base = float(np.mean(co.cv_matrix(clin, nf)))
    rng = np.random.default_rng(0)
    sizes = sorted({len(g) for g in mods.values()})
    null_sets = [(n, list(rng.choice(pool, n, replace=False))) for n in sizes for _ in range(a.n_null)]
    jobs = list(mods.values()) + [g for _, g in null_sets]
    C = Parallel(n_jobs=-1)(delayed(cv)(g) for g in jobs)
    real, nulls = C[:len(mods)], {}
    for (n, _), c in zip(null_sets, C[len(mods):]):
        nulls.setdefault(n, []).append(c)
    rows = []
    for (m, g), c in zip(mods.items(), real):
        ref = np.array(nulls[len(g)])
        rows.append({"module": m, "genes_used": len(g), "C": c, "gain_vs_clinical": c - base,
                     "random_median_C": float(np.median(ref)), "pct_of_random": 100 * (ref < c).mean(),
                     "p_vs_random": ((ref >= c).sum() + 1) / (len(ref) + 1)})
    df = pd.DataFrame(rows)
    df["q_vs_random"] = false_discovery_control(df["p_vs_random"])
    out = Path(str(a.modules.with_suffix("")) + ("_survival.csv" if a.target == "os" else f"_{a.target}.csv"))
    df.to_csv(out, index=False)
    print(f"target {a.target}: clinical only score = {base:.4f}")
    print(df.round(4).to_string(index=False))
    print(f"{(df.q_vs_random < 0.05).sum()} of {len(df)} modules beat random sets (q < 0.05); -> {out}")


if __name__ == "__main__":
    main()
