"""Tier hypothesis test with a random-gene null (TCGA-OV, OS).

H_tier: genes closer to the seed carry more prognostic signal (T0 > T1 > T2),
and adding tiers adds information. Each panel is scored as out-of-fold C-index
(survival_cv.Cohort.cv_c) and compared with N random gene sets of the same size,
built the same way (one feature per gene per omic).

    python tier_null_test.py [--n-null 1000] [--tiers data/literature_tiers.json] [--omics mRNA,CNA]

Without --tiers it tests the original 21-gene panel. Writes
data/rq1_tier_null_test[_lit]_<omics>.csv.
"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from survival_cv import DATA, ORIGINAL_TIERS, Cohort


def panels_for(T, literature):
    if literature:   # each tier, then cumulative sets from whatever tiers exist (T0..Tk)
        keys = sorted(T, key=lambda k: int(k[1:]))
        panels = {k: T[k] for k in keys}
        for i in range(1, len(keys)):
            name = "+".join(keys[:i + 1]) if i < 3 else f"T0..{keys[i]}"
            panels[name] = sum((T[k] for k in keys[:i + 1]), [])
        return panels
    T0, T1, T2 = T["T0"], T["T1"], T["T2"]
    return {"T0": T0, "T1": T1, "T2": T2, "T0+T1": T0 + T1, "T0+T2": T0 + T2,
            "T1+T2": T1 + T2, "T0+T1+T2": T0 + T1 + T2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-null", type=int, default=1000, help="random gene sets per panel size")
    ap.add_argument("--tiers", help="tiers JSON from build_tiers.py (default: original panel)")
    ap.add_argument("--omics", default="mRNA,CNA,MUT")
    ap.add_argument("--repeats", type=int, default=5, help="outer 5-fold CV repeats")
    a = ap.parse_args()

    T = json.load(open(a.tiers)) if a.tiers else ORIGINAL_TIERS
    panels = panels_for(T, bool(a.tiers))
    omics = a.omics.split(",")
    co = Cohort(omics, a.repeats)
    universe = co.universe(exclude=sum(T.values(), []))
    dropped = sorted({g for g in sum(T.values(), []) if g not in co.eligible([g])})
    if dropped:   # real and null panels must be built by the same rule
        print("not in the null-pool rule, left out of the panels:", dropped)
    panels = {k: co.eligible(g) for k, g in panels.items()}

    rng = np.random.default_rng(0)
    real = {k: co.cv_c(g) for k, g in panels.items()}
    sizes = sorted({len(g) for g in panels.values()})
    null = {n: np.array(Parallel(n_jobs=-1)(delayed(co.cv_c)(list(rng.choice(universe, n, replace=False)))
                                            for _ in range(a.n_null))) for n in sizes}

    rows = []
    for k, g in panels.items():
        nd = null[len(g)]
        rows.append({"panel": k, "genes": len(g), "in_data": co.features(g).shape[1], "C_oof": real[k],
                     "null_median": np.median(nd), "dC_vs_null": real[k] - np.median(nd),
                     "null_pctile": (nd < real[k]).mean() * 100,
                     "p_one_sided": ((nd >= real[k]).sum() + 1) / (len(nd) + 1)})
    res = pd.DataFrame(rows)
    res.to_csv(DATA / ("rq1_tier_null_test" + ("_lit" if a.tiers else "") + "_" + "-".join(omics) + ".csv"), index=False)
    pd.set_option("display.width", 140)
    print(res.round(3).to_string(index=False))
    print(f"\nnull sets per size: {a.n_null}; folds: 5 x {a.repeats} repeats; ridge Cox, alpha tuned in inner CV; "
          f"omics {omics}; n={len(co.pts)}")


if __name__ == "__main__":
    main()
