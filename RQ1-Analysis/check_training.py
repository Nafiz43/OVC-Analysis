"""Sanity checks for the survival CV: sign, permuted labels, planted signal, penalty sweep, elastic net.

    python check_training.py        # uses data/literature_tiers.json, all three omics
"""
import json
import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis

from survival_cv import DATA, Cohort, fit_c

warnings.filterwarnings("ignore")
PANELS = json.load(open(DATA / "literature_tiers.json"))
co = Cohort()
y, rng = co.y, np.random.default_rng(1)
G = PANELS["T0"]
X = co.features(G)


def cv(X, yy, model):
    return np.mean([fit_c(X[tr], yy[tr], X[te], yy[te], None, model()) for rep in co.folds for tr, te in rep])


ridge = lambda a: (lambda: CoxPHSurvivalAnalysis(alpha=a))

print("1 T0 real C, alpha=10:", round(cv(X, y, ridge(10)), 3), "| same as cv_c:", round(co.cv_c(G), 3))
print("2 permuted labels (5 shuffles):", [round(cv(X, y[rng.permutation(len(y))], ridge(10)), 3) for _ in range(5)])
# 3 planted signal: survival times driven by the first mRNA feature, same censoring pattern
for beta in (0.3, 0.7):
    t = rng.exponential(np.exp(-beta * StandardScaler().fit_transform(X)[:, 0])) * 30
    ys = np.array(list(zip(y["e"], t)), dtype=y.dtype)
    print(f"3 planted signal beta={beta}: C =", round(cv(X, ys, ridge(10)), 3))
print("4 penalty sweep T0:", {a: round(cv(X, y, ridge(a)), 3) for a in (0.1, 1, 10, 100, 1000)})
print("4b penalty sweep T2:", {a: round(cv(co.features(PANELS['T2']), y, ridge(a)), 3) for a in (0.1, 1, 10, 100, 1000)})
print("5 elastic net (Coxnet l1=0.5, fixed alpha path min):",
      round(cv(X, y, lambda: CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.05, n_alphas=30)), 3))
