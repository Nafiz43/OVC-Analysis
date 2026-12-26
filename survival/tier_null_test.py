"""Score gene tiers and their combinations against a random-gene null (TCGA-OV, OS).

Each panel (every tier, and every cumulative tier set) is scored as out-of-fold C-index
(survival_cv.Cohort.cv_c) and compared with N random gene sets of the same size,
built the same way (one feature per gene per omic).

    python tier_null_test.py [--n-null 1000] [--tiers data/literature_tiers.json] [--omics mRNA,CNA]

Without --tiers it tests the built-in example panel. With --clinical, every model (real and
random) also gets age, stage, grade and residual disease, so p tells whether a panel adds more
to the clinical model than random genes do. Writes data/tier_null_test[_lit][_clin]_<omics>.csv.
"""
import argparse
import hashlib
import json
from pathlib import Path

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
    ap.add_argument("--tiers", help="tiers JSON from build_tiers.py (default: built-in example panel)")
    ap.add_argument("--omics", default="mRNA,CNA,MUT")
    ap.add_argument("--repeats", type=int, default=5, help="outer 5-fold CV repeats")
    ap.add_argument("--clinical", action="store_true",
                    help="add age, stage, grade and residual disease to every model (real and null), "
                         "and report the clinical-only C-index and each panel's gain over it")
    ap.add_argument("--out", help="output CSV (default: data/tier_null_test[_lit][_clin]_<omics>.csv)")
    a = ap.parse_args()

    T = json.load(open(a.tiers)) if a.tiers else ORIGINAL_TIERS
    panels = panels_for(T, bool(a.tiers))
    omics = a.omics.split(",")
    co = Cohort(omics, a.repeats, clinical=a.clinical)
    universe = co.universe(exclude=sum(T.values(), []))
    dropped = sorted({g for g in sum(T.values(), []) if g not in co.eligible([g])})
    if dropped:   # real and null panels must be built by the same rule
        print("not in the null-pool rule, left out of the panels:", dropped)
    panels = {k: co.eligible(g) for k, g in panels.items()}

    rng = np.random.default_rng(0)
    real = {}
    for k, g in panels.items():
        real[k] = co.cv_c(g, a.clinical)
        print(f"real {k} ({len(g)} genes): C = {real[k]:.3f}", flush=True)
    base = co.cv_c([], True) if a.clinical else None
    sizes = sorted({len(g) for g in panels.values()})
    out = Path(a.out or DATA / ("tier_null_test" + ("_lit" if a.tiers else "") + ("_clin" if a.clinical else "") + "_" + "-".join(omics) + ".csv"))
    null, cohort = {}, co.fingerprint()
    for n in sizes:   # each size is saved when done, so a restart skips it
        sets = [list(rng.choice(universe, n, replace=False)) for _ in range(a.n_null)]
        cache = out.with_suffix(f".null{n}.npz")
        key = hashlib.sha256(json.dumps([cohort, a.clinical, sets]).encode()).hexdigest()   # the panels cover pool, size and count
        if cache.exists() and str(np.load(cache)["key"]) == key:
            null[n] = np.load(cache)["null"]
        else:
            null[n] = np.array(Parallel(n_jobs=-1, verbose=5)(delayed(co.cv_c)(s, a.clinical) for s in sets))
            np.savez(cache, null=null[n], key=key)
        print(f"null size {n}: median C = {np.median(null[n]):.3f}", flush=True)

    rows = []
    for k, g in panels.items():
        nd = null[len(g)]
        rows.append({"panel": k, "genes": len(g), "in_data": co.features(g).shape[1], "C_oof": real[k],
                     "null_median": np.median(nd), "dC_vs_null": real[k] - np.median(nd),
                     "null_pctile": (nd < real[k]).mean() * 100,
                     "p_one_sided": ((nd >= real[k]).sum() + 1) / (len(nd) + 1),
                     **({"dC_vs_clinical": real[k] - base} if a.clinical else {})})
    res = pd.DataFrame(rows)
    if a.clinical:
        res = pd.concat([pd.DataFrame([{"panel": "clinical only", "genes": 0, "in_data": 4, "C_oof": base}]), res])
    res.to_csv(out, index=False)
    pd.set_option("display.width", 140)
    print(res.round(3).to_string(index=False))
    print(f"\nnull sets per size: {a.n_null}; folds: 5 x {a.repeats} repeats; ridge Cox, alpha tuned in inner CV; "
          f"omics {omics}; n={len(co.pts)}")


if __name__ == "__main__":
    main()
