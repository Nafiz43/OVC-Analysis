"""Shared survival-CV core for the panel scripts (TCGA-OV overall survival).

One place for: loading the three omics tables, building per-gene features,
and the out-of-fold C-index (ridge Cox, penalty tuned by inner 3-fold CV,
5-fold x REPEATS outer CV, identical folds for every gene panel).

    from survival_cv import Cohort
    c = Cohort(("mRNA", "CNA"))
    c.cv_c(["TP53", "BRCA1"])      # out-of-fold C-index

Paths are relative to this folder, so it works from any working directory.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
# (file, patient-id column). Clinical OS columns live in the mRNA table.
OMIC_FILES = {
    "mRNA": ("mrna_ov_tcga.csv", "PATIENT_ID"),
    "CNA": ("cna_ov_tcga (1).csv", "PATIENT_ID"),
    "MUT": ("final_df_ov_tcga_mutations.csv", "Unnamed: 0"),
}
CLIN = ["OS_MONTHS", "OS_STATUS"]
# Clinical covariates for the baseline (from get_clinical.py); missing values -> training-fold median.
CLINICAL_FILE = DATA / "clinical_ov_tcga.csv"
CLINICAL_VARS = ["age", "stage", "grade", "residual"]
ALPHAS = (1, 10, 100, 1000)   # ridge penalty grid
# Outcomes (--target in the panel scripts). Survival targets are scored by the C-index, the others
# by ROC AUC (macro one-vs-rest for subtype); every report's "C" column holds that score.
TARGETS_FILE = DATA / "targets_ov_tcga.csv"     # from get_targets.py
TARGETS = {"os": "surv", "pfs": "surv", "dss": "surv", "platinum": "binary", "subtype": "multi"}
# Built-in example panel (21 genes in three tiers), used when no tiers file is given.
ORIGINAL_TIERS = {
    "T0": ["TP53", "BRCA1", "BRCA2", "PIK3CA", "KRAS", "ARID1A", "CCNE1", "MYC", "NF1", "RB1"],
    "T1": ["PARP1", "RAD51", "AKT2", "YAP1", "BRAF", "EZH2", "CDK2", "BRD4", "PVT1"],
    "T2": ["PIK3IP1", "RAC1"],
}


def load_table(name):
    fname, idx = OMIC_FILES[name]
    d = pd.read_csv(DATA / fname).rename(columns={idx: "PATIENT_ID"}).set_index("PATIENT_ID")
    d.index = d.index.astype(str).str.strip()
    d = d[~d.index.duplicated()]
    return d.loc[:, ~d.columns.duplicated()]


class Cohort:
    """Patients with all requested omics and known OS, plus fixed CV folds."""

    def __init__(self, omics=("mRNA", "CNA", "MUT"), repeats=5, clinical=False, target="os"):
        self.omic_names = list(omics)
        src = {k: load_table(k) for k in set(self.omic_names) | {"mRNA"}}
        pts = src["mRNA"].index
        for o in self.omic_names:
            pts = pts.intersection(src[o].index)
        self.target, self.kind = target, TARGETS[target]
        if target == "os":
            y_df = src["mRNA"].loc[pts, CLIN].rename(columns={"OS_MONTHS": "t", "OS_STATUS": "e"})
        else:
            if not TARGETS_FILE.exists():
                raise FileNotFoundError(f"{TARGETS_FILE} missing; run python get_targets.py")
            t = pd.read_csv(TARGETS_FILE).drop_duplicates("PATIENT_ID").set_index("PATIENT_ID").reindex(pts)
            y_df = (t[[f"{target.upper()}_MONTHS", f"{target.upper()}_STATUS"]].set_axis(["t", "e"], axis=1)
                    if self.kind == "surv" else t[[target]].set_axis(["y"], axis=1))
        y_df = y_df.dropna()
        self.pts = y_df.index
        if self.kind == "surv":
            self.y = np.array(list(zip(y_df.e.astype(int).astype(bool), y_df.t.astype(float))),
                              dtype=[("e", "?"), ("t", "<f8")])
        else:
            self.y = pd.factorize(y_df.y, sort=True)[0]
        self.omics = [(src[k].loc[self.pts].drop(columns=CLIN, errors="ignore").apply(pd.to_numeric, errors="coerce"), k)
                      for k in self.omic_names]
        self.folds = [list(KFold(5, shuffle=True, random_state=r).split(self.pts)) for r in range(repeats)]
        # Same patients with or without clinical data, so C-indices are comparable.
        self.clin = None
        if clinical:
            if not CLINICAL_FILE.exists():
                raise FileNotFoundError(f"{CLINICAL_FILE} missing; run python get_clinical.py")
            c = pd.read_csv(CLINICAL_FILE).drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
            self.clin = c.reindex(self.pts)[CLINICAL_VARS].astype(float)
            print("clinical covariates present:", {v: int(self.clin[v].notna().sum()) for v in CLINICAL_VARS})
        print(f"target {target}: patients {len(self.pts)}, " + (f"events {self.y['e'].mean():.0%}" if self.kind == "surv"
              else "classes " + str(np.bincount(self.y).tolist())))

    def fingerprint(self):
        """Hash of everything that decides a score: patients, outcomes, omics, clinical data and folds.
        Caches of null scores store it, so a changed input is never compared with old nulls."""
        h = hashlib.sha256(repr((self.target, self.omic_names, list(self.pts), self.y.tolist())).encode())
        for t in [o for o, _ in self.omics] + ([self.clin] if self.clin is not None else []):
            h.update(repr(list(t.columns)).encode())
            h.update(t.to_numpy(float).tobytes())
        for rep in self.folds:
            for tr, te in rep:
                h.update(te.astype(np.int64).tobytes())
        return h.hexdigest()

    def universe(self, exclude=()):
        """Pool for random-gene null panels, built by the same rule a real panel gene
        must meet (see eligible): present in every continuous omic (mRNA, CNA) and no
        first-omic value above |10|. MUT is optional for both: a gene with no MUT
        column has no recorded mutation, so it simply adds no MUT feature."""
        return sorted(self._eligible() - set(exclude))

    def eligible(self, genes):
        """The genes of a panel that meet the null-pool rule, in panel order."""
        ok = self._eligible()
        return [g for g in genes if g in ok]

    def _eligible(self):
        first = self.omics[0][0]
        wild = set(first.columns[(first.abs() > 10).any()])
        return set.intersection(*[set(o.columns) for o, s in self.omics if s != "MUT"]) - wild

    def features(self, genes, clinical=False):
        """Gene features (missing -> 0); with clinical=True the clinical covariates are added
        (missing kept as NaN and filled inside each training fold)."""
        X = pd.concat([o[[g for g in genes if g in o.columns]].add_suffix("_" + s) for o, s in self.omics], axis=1)
        X = X.fillna(0.0)
        X = X.loc[:, X.std() > 0]
        if clinical:
            X = pd.concat([X, self.clin.add_prefix("clin_")], axis=1)
        return X.to_numpy()

    def cv_c(self, genes, clinical=False):
        """Mean out-of-fold C-index of a ridge Cox model on `genes` (plus the clinical covariates)."""
        return np.mean(self.cv_folds(genes, clinical))

    def cv_folds(self, genes, clinical=False):
        """Out-of-fold C-index of every fold, repeat by repeat (5 x repeats values)."""
        # Clinical covariates are the last columns; they stay unpenalized so genes are tested on top
        # of an intact clinical model (only the gene features are shrunk).
        return self.cv_matrix(self.features(genes, clinical), self.clin.shape[1] if clinical else 0)

    def cv_fold(self, genes, r, tr, te, clinical=False):
        """Out-of-fold score of one outer fold (repeat r), for panels that are chosen inside the fold."""
        return self._fold(self.features(genes, clinical), r, tr, te, self.clin.shape[1] if clinical else 0)

    def score(self, Xtr, ytr, Xte, yte, a, n_free=0, weights=None):
        """Fit on train, score on test: C-index (survival targets) or ROC AUC (the others)."""
        if self.kind == "surv":
            return fit_c(Xtr, ytr, Xte, yte, a, n_free=n_free, weights=weights)
        return fit_auc(Xtr, ytr, Xte, yte, a, n_free, weights, self.kind == "multi")

    def cv_matrix(self, X, n_free=0, weights=None):
        """Out-of-fold score of every fold for a ready feature matrix (last n_free columns unpenalized;
        `weights` scales the penalty of each other column)."""
        return [self._fold(X, r, tr, te, n_free, weights) for r, rep in enumerate(self.folds) for tr, te in rep]

    def _fold(self, X, r, tr, te, n_free=0, weights=None):
        y, inner = self.y, list(KFold(3, shuffle=True, random_state=100 + r).split(tr))
        a = max(ALPHAS, key=lambda a: np.mean([self.score(X[tr[i]], y[tr[i]], X[tr[j]], y[tr[j]], a, n_free, weights)
                                                for i, j in inner]))
        return self.score(X[tr], y[tr], X[te], y[te], a, n_free, weights)


def fit_c(Xtr, ytr, Xte, yte, a, model=None, n_free=0, weights=None):
    """Fill missing values with training medians, scale on train, fit ridge Cox (or `model`),
    return C-index on test. The last n_free columns get no penalty; `weights` (one per penalized
    column) multiplies the penalty of each column."""
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        med = np.nanmedian(Xtr, axis=0)
        Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    k = Xtr.shape[1] - n_free
    w = np.ones(k) if weights is None else np.asarray(weights, float)
    alpha = np.r_[float(a) * w, np.zeros(n_free)] if (n_free or weights is not None) else a
    m = (model or CoxPHSurvivalAnalysis(alpha=alpha)).fit(sc.transform(Xtr), ytr)
    return concordance_index_censored(yte["e"], yte["t"], m.predict(sc.transform(Xte)))[0]


def fit_auc(Xtr, ytr, Xte, yte, a, n_free=0, weights=None, multi=False):
    """Ridge logistic regression (C = 1/a), same filling and scaling as fit_c; ROC AUC on test
    (macro one-vs-rest for several classes). The last n_free columns are scaled up 100x after
    standardizing, which makes their penalty 10,000x weaker (in effect unpenalized); `weights`
    scales the penalty of the other columns."""
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        med = np.nanmedian(Xtr, axis=0)
        Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    k = Xtr.shape[1] - n_free
    f = np.r_[1 / np.sqrt(np.ones(k) if weights is None else np.asarray(weights, float)), np.full(n_free, 100.0)]
    m = LogisticRegression(C=1 / a, max_iter=5000).fit(Xtr * f, ytr)
    p = m.predict_proba(Xte * f)
    if len(np.unique(yte)) < 2:
        return np.nan
    return roc_auc_score(yte, p, multi_class="ovr", labels=m.classes_) if multi else roc_auc_score(yte, p[:, 1])
