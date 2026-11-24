"""Tier hypothesis test with a random-gene null (TCGA-OV, OS).

H_tier: genes closer to the seed carry more prognostic signal (T0 > T1 > T2),
and adding tiers adds information. Each panel is scored as out-of-fold C-index
(ridge Cox with nested penalty tuning, 5-fold x R repeats, identical folds for every panel) and compared with
N random gene sets of the same size, built the same way (mRNA + CNA + MUT per gene).
Run from RQ1-Analysis/:  .venv/bin/python tier_null_test.py [N_NULL] [tiers.json] [mRNA,CNA]
"""
import json, sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

N_NULL = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
REPEATS = 5
OMICS = (sys.argv[3] if len(sys.argv) > 3 else "mRNA,CNA,MUT").split(",")
ALPHAS = (1, 10, 100, 1000)   # ridge penalty, tuned by inner 3-fold CV in each training fold
CLIN = ["OS_MONTHS", "OS_STATUS"]

TIERS = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
if TIERS:   # literature tiers from build_tiers.py
    T = TIERS
    PANELS = {**T, "T0+T1": T["T0"] + T["T1"], "T0+T1+T2": T["T0"] + T["T1"] + T["T2"],
              "T0..T3": sum(T.values(), [])}
else:       # original panel
    T = {"T0": ["TP53", "BRCA1", "BRCA2", "PIK3CA", "KRAS", "ARID1A", "CCNE1", "MYC", "NF1", "RB1"],
         "T1": ["PARP1", "RAD51", "AKT2", "YAP1", "BRAF", "EZH2", "CDK2", "BRD4", "PVT1"],
         "T2": ["PIK3IP1", "RAC1"]}
    T0, T1, T2 = T["T0"], T["T1"], T["T2"]
    PANELS = {"T0": T0, "T1": T1, "T2": T2, "T0+T1": T0 + T1, "T0+T2": T0 + T2,
              "T1+T2": T1 + T2, "T0+T1+T2": T0 + T1 + T2}
ALL_PANEL = sorted(set(sum(T.values(), [])))


def load(path, idx):
    d = pd.read_csv(path).rename(columns={idx: "PATIENT_ID"}).set_index("PATIENT_ID")
    d.index = d.index.astype(str).str.strip()
    d = d[~d.index.duplicated()]
    return d.loc[:, ~d.columns.duplicated()]


mrna = load("data/mrna_ov_tcga.csv", "PATIENT_ID")
cna = load("data/cna_ov_tcga (1).csv", "PATIENT_ID")
mut = load("data/final_df_ov_tcga_mutations.csv", "Unnamed: 0")
src = {"mRNA": mrna, "CNA": cna, "MUT": mut}
pts = mrna.index
for o in OMICS: pts = pts.intersection(src[o].index)
y_df = mrna.loc[pts, CLIN].dropna()
pts = y_df.index
y = np.array(list(zip(y_df.OS_STATUS.astype(bool), y_df.OS_MONTHS.astype(float))),
             dtype=[("e", "?"), ("t", "<f8")])
omics = [(o.loc[pts].drop(columns=CLIN, errors="ignore").apply(pd.to_numeric, errors="coerce"), s)
         for o, s in [(src[k], k) for k in OMICS]]
print(f"patients {len(pts)}, events {y['e'].mean():.0%}")

# Null universe: genes present in all three omics (as most panel genes are).
wild = set(omics[0][0].columns[(omics[0][0].abs() > 10).any()])
universe = sorted(set.intersection(*[set(o.columns) for o, _ in omics]) - set(ALL_PANEL) - wild)
folds = [list(KFold(5, shuffle=True, random_state=r).split(pts)) for r in range(REPEATS)]


def features(genes):
    X = pd.concat([o[[g for g in genes if g in o.columns]].add_suffix("_" + s) for o, s in omics], axis=1)
    X = X.fillna(0.0)
    return X.loc[:, X.std() > 0].to_numpy()


def fit_c(Xtr, ytr, Xte, yte, a):
    sc = StandardScaler().fit(Xtr)
    m = CoxPHSurvivalAnalysis(alpha=a).fit(sc.transform(Xtr), ytr)
    return concordance_index_censored(yte["e"], yte["t"], m.predict(sc.transform(Xte)))[0]


def cv_c(genes):
    X = features(genes)
    cs = []
    for r, rep in enumerate(folds):
        for tr, te in rep:
            inner = list(KFold(3, shuffle=True, random_state=100 + r).split(tr))
            a = max(ALPHAS, key=lambda a: np.mean([fit_c(X[tr[i]], y[tr[i]], X[tr[j]], y[tr[j]], a) for i, j in inner]))
            cs.append(fit_c(X[tr], y[tr], X[te], y[te], a))
    return np.mean(cs)

rng = np.random.default_rng(0)
real = {k: cv_c(g) for k, g in PANELS.items()}
sizes = sorted({len(g) for g in PANELS.values()})
null = {n: np.array(Parallel(n_jobs=-1)(delayed(cv_c)(list(rng.choice(universe, n, replace=False)))
                                        for _ in range(N_NULL))) for n in sizes}

rows = []
for k, g in PANELS.items():
    nd = null[len(g)]
    rows.append({"panel": k, "genes": len(g), "in_data": features(g).shape[1], "C_oof": real[k], "null_median": np.median(nd),
                 "dC_vs_null": real[k] - np.median(nd),
                 "null_pctile": (nd < real[k]).mean() * 100, "p_one_sided": ((nd >= real[k]).sum() + 1) / (len(nd) + 1)})
res = pd.DataFrame(rows)
res.to_csv("data/rq1_tier_null_test" + ("_lit" if TIERS else "") + "_" + "-".join(OMICS) + ".csv", index=False)
pd.set_option("display.width", 140)
print(res.round(3).to_string(index=False))
print(f"\nnull sets per size: {N_NULL}; folds: 5 x {REPEATS} repeats; ridge Cox, alpha tuned in inner CV; omics {OMICS}; n={len(pts)}")
