"""Pre-declared grid of 32 ways to build literature tiers, all tested on one shared null.

Grid: text unit (sentence|paragraph) x edge threshold (2|4 articles) x context
(any text | survival/prognosis text only) x seeds (the 10 T0 genes in build_tiers.py | 10 genes most named
in survival text) x ranking (link strength | random draw). Every tier has 10 genes,
so all tiers share one null of 500 random 10-gene sets (mRNA+CNA, n=299).
Per variant: C and null p for each tier, and a gradient test (slope of C over tier
index, vs slopes of random null sets). All 32 are reported; BH correction across them.
Run:  python tier_variants.py [N_NULL]      (N_NULL default 500; null cached in data/null_size10_mRNA-CNA.npy)
"""
import hashlib, itertools, json, os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import false_discovery_control
from build_tiers import build, vocab, prognostic_seeds, T0 as SEED0
from survival_cv import DATA, Cohort

warnings.filterwarnings("ignore")
digest_of = lambda v: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
N10 = int(sys.argv[1]) if len(sys.argv) > 1 else 500
co = Cohort(("mRNA", "CNA"))
lit_tiers = json.load(open(DATA / "literature_tiers.json"))
universe = co.universe(exclude=sum(lit_tiers.values(), []))   # same pool as tier_null_test --tiers literature

genes = frozenset(co.eligible(sorted(vocab(("mRNA", "CNA")))))   # same rule as the null pool
lit_seeds = prognostic_seeds(genes)
print("literature prognostic seeds:", lit_seeds)
variants = {}
for unit, m, prog, (sname, seeds), rank in itertools.product(
        ("sentence", "paragraph"), (2, 4), (False, True), (("orig", SEED0), ("lit", lit_seeds)), ("strength", "random")):
    variants[f"{unit[:4]}|min{m}|{'prog' if prog else 'any'}|{sname}|{rank[:4]}"] = build(
        genes, unit, m, prog, seeds, rank)
json.dump(variants, open(DATA / "tier_variants.json", "w"), indent=1)

used = set().union(*[set(g) for t in variants.values() for g in t.values()])
universe = [g for g in universe if g not in used]
panels = sorted({tuple(g) for t in variants.values() for g in t.values()})
print(f"{len(variants)} variants, {len(panels)} unique panels; null pool {len(universe)} genes")
score = dict(zip(panels, Parallel(n_jobs=-1)(delayed(co.cv_c)(list(p)) for p in panels)))
rng = np.random.default_rng(0)
NULL_F = DATA / "null_size10_mRNA-CNA.npz"
# The cache is valid only for the same pool, size, folds and omics.
key = digest_of({"universe": universe, "n": N10, "repeats": len(co.folds), "omics": co.omic_names})
cached = np.load(NULL_F) if os.path.exists(NULL_F) else None
if cached is not None and str(cached["key"]) == key:
    null = cached["null"]
else:
    if cached is not None:
        print("null cache is stale (different gene pool or settings); recomputing")
    null = np.array(Parallel(n_jobs=-1)(delayed(co.cv_c)(list(rng.choice(universe, 10, replace=False))) for _ in range(N10)))
    np.savez(NULL_F, null=null, key=key)
slope_rng = np.random.default_rng(1)   # independent of whether the null came from the cache


def slope(c):
    return np.polyfit(np.arange(len(c)), c, 1)[0]


rows = []
for name, t in variants.items():
    c = [score[tuple(g)] for g in t.values()]
    pt = [((null >= x).sum() + 1) / (len(null) + 1) for x in c]
    row = {"variant": name, "tiers": len(c), **{f"C_T{k}": round(x, 3) for k, x in enumerate(c)},
           "p_T0": pt[0], "best_tier_p": min(pt)}
    if len(c) >= 2:   # a gradient needs at least two tiers; sparser graphs are reported, not tested
        null_slopes = np.polyfit(np.arange(len(c)), slope_rng.choice(null, (20000, len(c))).T, 1)[0]
        row |= {"slope": slope(c), "p_gradient": (null_slopes <= slope(c)).mean()}
    rows.append(row)
res = pd.DataFrame(rows)
if "p_gradient" in res:   # absent when no variant reached two tiers
    ok = res.p_gradient.notna()
    res.loc[ok, "q_gradient"] = false_discovery_control(res.p_gradient[ok].clip(1e-4))
# T0 is one of only a few distinct seed panels; correct over the distinct tests, not 32 copies.
t0 = {name: tuple(t["T0"]) for name, t in variants.items()}
p_by_panel = res.groupby(res.variant.map(t0)).p_T0.first()
q_by_panel = dict(zip(p_by_panel.index, false_discovery_control(p_by_panel.to_numpy())))
res["q_T0"] = res.variant.map(t0).map(q_by_panel)
res.to_csv(DATA / "tier_variants_results.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print(res.round(3).to_string(index=False))
print(f"\nnull: {N10} random 10-gene sets, median C {np.median(null):.3f}, 95th pct {np.percentile(null, 95):.3f}")
