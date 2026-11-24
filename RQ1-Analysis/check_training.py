"""Sanity checks for tier_null_test.py training: sign, permutation, planted signal, penalty, cohort size."""
import sys; sys.argv = ["x", "1", "data/literature_tiers.json"]
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
exec(open("tier_null_test.py").read().split("rng = np.random")[0])   # reuse data + cv_c exactly as the test uses them
from sksurv.linear_model import CoxnetSurvivalAnalysis
rng = np.random.default_rng(1)
G = PANELS["T0"]; X = features(G)

def cv(X, yy, model):
    cs = []
    for rep in folds:
        for tr, te in rep:
            sc = StandardScaler().fit(X[tr]); m = model().fit(sc.transform(X[tr]), yy[tr])
            cs.append(concordance_index_censored(yy["e"][te], yy["t"][te], m.predict(sc.transform(X[te])))[0])
    return np.mean(cs)
ridge = lambda a: (lambda: CoxPHSurvivalAnalysis(alpha=a))

print("1 T0 real C, alpha=10:", round(cv(X, y, ridge(10)), 3), "| same as cv_c:", round(cv_c(G), 3))
print("2 permuted labels (5 shuffles):", [round(cv(X, y[rng.permutation(len(y))], ridge(10)), 3) for _ in range(5)])
# 3 planted signal: survival times driven by the first mRNA feature, same censoring pattern
for beta in (0.3, 0.7):
    t = rng.exponential(np.exp(-beta * StandardScaler().fit_transform(X)[:, 0])) * 30
    ys = np.array(list(zip(y["e"], t)), dtype=y.dtype)
    print(f"3 planted signal beta={beta}: C =", round(cv(X, ys, ridge(10)), 3))
print("4 penalty sweep T0:", {a: round(cv(X, y, ridge(a)), 3) for a in (0.1, 1, 10, 100, 1000)})
print("4b penalty sweep T2:", {a: round(cv(features(PANELS['T2']), y, ridge(a)), 3) for a in (0.1, 1, 10, 100, 1000)})
print("5 elastic net (Coxnet l1=0.5, fixed alpha path min):",
      round(cv(X, y, lambda: CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.05, n_alphas=30)), 3))
