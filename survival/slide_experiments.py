"""Round 5 slide tests (pre-registered in data/research_log.md): S1, S2, S2b, S3.

    python slide_experiments.py --feats DIR [--only s1,s2,s3]

--feats: <PATIENT_ID>.npz files from slide_features.py (Phikon-v2 tile features).
S1   mean tile feature -> subtype (ridge logistic, inner CV for C), macro one-vs-rest AUC.
S2   mean tile feature -> module score (RidgeCV), out-of-fold Pearson r; literature modules vs
     20 size-matched random sets per module (S2) and 20 sets also matched on within-set mean
     pairwise r (S2b); one-sided Mann-Whitney.
S3   gated-attention MIL (ABMIL) for subtype + an auxiliary head that regresses K gene-set scores:
     arms none | literature | random | reactome; AUC(literature) - AUC(random), patient bootstrap.
CV: 5-fold stratified on subtype x 5 repeats (seeds 0-4); out-of-fold outputs are averaged over
the repeats per patient before the metric. Output: data/slides/ (CSV per test) and a printed summary.
"""
import argparse
import io
import os
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import mannwhitneyu, norm, pearsonr, rankdata, spearmanr
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DATA = HERE / "data"
MODS = DATA / os.getenv("OVC_MODULES", "modules_corpus4011")  # set OVC_MODULES to use another module set
OUT = DATA / "slides"
REACTOME = "https://reactome.org/download/current/ReactomePathways.gmt.zip"
REPEATS, FOLDS, N_NULL, N_BOOT = 5, 5, 20, 2000


def folds(y):
    for r in range(REPEATS):
        for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=r).split(np.zeros(len(y)), y):
            yield r, tr, te


def macro_auc(y, p, w=None):
    return np.mean([roc_auc_score(y == k, p[:, k], sample_weight=w) for k in range(p.shape[1])])


def boot_diff(y, p1, p0):
    """AUC(p1) - AUC(p0), 95% CI and one-sided p over patient resamples."""
    rng, d = np.random.default_rng(0), []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        d.append(macro_auc(y, p1, w) - macro_auc(y, p0, w))
    d = np.array(d)
    return macro_auc(y, p1) - macro_auc(y, p0), *np.percentile(d, [2.5, 97.5]), ((d <= 0).sum() + 1) / (len(d) + 1)


def load(feats_dir):
    t = pd.read_csv(DATA / "targets_ov_tcga.csv").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")["subtype"].dropna()
    m = pd.read_csv(DATA / "mrna_ov_tcga.csv").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    pts = sorted(p for p in t.index if p in m.index and (feats_dir / f"{p}.npz").exists())
    bags = [np.load(feats_dir / f"{p}.npz")["feats"].astype(np.float32) for p in pts]
    keep = [i for i, b in enumerate(bags) if len(b)]
    pts, bags = [pts[i] for i in keep], [bags[i] for i in keep]
    classes = sorted(t.unique())
    y = np.array([classes.index(t[p]) for p in pts])
    m = m.loc[:, ~m.columns.duplicated()].apply(pd.to_numeric, errors="coerce").reindex(pts)
    e = pd.read_csv(MODS / "gene_modules_edges.csv")
    net = sorted((set(e.gene_a) | set(e.gene_b)) & set(m.columns))
    X = m[net]
    X = X.loc[:, X.notna().all() & (X.std() > 0)]
    X = (X - X.mean()) / X.std()
    return pts, bags, y, classes, X


def gene_sets(X, rng):
    genes = list(X.columns)
    gi = {g: i for i, g in enumerate(genes)}
    C = np.corrcoef(X.to_numpy().T)
    mr = lambda idx: (C[np.ix_(idx, idx)].sum() - len(idx)) / (len(idx) * (len(idx) - 1))
    lit = {m: [gi[g] for g in gs if g in gi] for m, gs in json.loads((MODS / "gene_modules.json").read_text()).items()}
    lit = {m: v for m, v in lit.items() if len(v) >= 3}
    rand, matched = {}, {}
    for m, idx in lit.items():
        draws = [rng.choice(len(genes), len(idx), replace=False) for _ in range(5000)]
        rand[m] = draws[:N_NULL]
        r = np.array([mr(d) for d in draws])
        matched[m] = [draws[i] for i in np.argsort(np.abs(r - mr(idx)))[:N_NULL]]
    return genes, lit, rand, matched, mr


def reactome_like(lit, genes, rng):
    f = OUT / "ReactomePathways.gmt"
    if not f.exists():
        z = urllib.request.urlopen(urllib.request.Request(REACTOME, headers={"User-Agent": "gene-module-validation"}), timeout=300).read()
        f.write_bytes(zipfile.ZipFile(io.BytesIO(z)).read("ReactomePathways.gmt"))
    gi = {g: i for i, g in enumerate(genes)}
    sets = [[gi[g] for g in p[2:] if g in gi] for p in (l.rstrip("\n").split("\t") for l in open(f))]
    sets = [s for s in sets if len(s) >= 3]
    used, out = set(), {}
    for m, idx in lit.items():   # nearest size, each pathway used once, ties broken at random
        cand = [i for i in rng.permutation(len(sets)) if i not in used]
        best = min(cand, key=lambda i: abs(len(sets[i]) - len(idx)))
        used.add(best)
        out[m] = sets[best]
    return out


def scores(X, sets):
    A = X.to_numpy()
    return np.column_stack([A[:, idx].mean(1) for idx in sets])


def s1(F, y):
    P = np.zeros((REPEATS, len(y), y.max() + 1))
    for r, tr, te in folds(y):
        sc = StandardScaler().fit(F[tr])
        clf = LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=5, max_iter=5000, scoring="roc_auc_ovr")
        P[r, te] = clf.fit(sc.transform(F[tr]), y[tr]).predict_proba(sc.transform(F[te]))
    p = P.mean(0)
    rng = np.random.default_rng(0)
    b = [macro_auc(y, p, np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))) for _ in range(N_BOOT)]
    return macro_auc(y, p), *np.percentile(b, [2.5, 97.5]), p


def oof_r(F, Y, y):
    Pr = np.zeros((REPEATS,) + Y.shape)
    for r, tr, te in folds(y):
        sc = StandardScaler().fit(F[tr])
        Pr[r, te] = RidgeCV(alphas=np.logspace(-1, 5, 13), alpha_per_target=True).fit(sc.transform(F[tr]), Y[tr]).predict(sc.transform(F[te]))
    p = Pr.mean(0)
    return np.array([pearsonr(p[:, k], Y[:, k])[0] for k in range(Y.shape[1])])


class ABMIL(nn.Module):
    def __init__(self, n_cls, n_aux, d=1024, h=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.25))
        self.a, self.b, self.w = nn.Linear(h, 128), nn.Linear(h, 128), nn.Linear(128, 1)
        self.cls, self.aux = nn.Linear(h, n_cls), nn.Linear(h, max(n_aux, 1))

    def forward(self, x):
        z = self.enc(x)
        att = torch.softmax(self.w(torch.tanh(self.a(z)) * torch.sigmoid(self.b(z))), 0)
        s = (att * z).sum(0)
        return self.cls(s), self.aux(s)


def s3(bags, y, aux, epochs=30, lam=1.0):
    """OOF subtype probabilities (averaged over repeats) for ABMIL with an optional auxiliary target matrix."""
    dev = "cuda"
    B = [torch.from_numpy(b).half().to(dev) for b in bags]
    P = np.zeros((REPEATS, len(y), y.max() + 1))
    for r, tr, te in folds(y):
        torch.manual_seed(1000 * r + int(te[0]))           # same init for every arm in this fold
        model = ABMIL(y.max() + 1, 0 if aux is None else aux.shape[1]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        if aux is not None:
            mu, sd = aux[tr].mean(0), aux[tr].std(0) + 1e-8
            A = torch.from_numpy((aux - mu) / sd).float().to(dev)
        rng = np.random.default_rng(r)
        model.train()
        for _ in range(epochs):
            for i in rng.permutation(tr):
                c, a = model(B[i].float())
                loss = nn.functional.cross_entropy(c[None], torch.tensor([y[i]], device=dev))
                if aux is not None:
                    loss = loss + lam * nn.functional.mse_loss(a, A[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            P[r, te] = np.stack([torch.softmax(model(B[i].float())[0], 0).cpu().numpy() for i in te])
    return P.mean(0)


def stratified(df):
    """Rank-sum test inside the matching bins (van Elteren), and the null median reweighted to the network's bin mix."""
    T = V = 0.0
    w = pd.Series(0.0, index=df.index)
    for _, g in df.groupby("bin"):
        n, k = int((g.network == 1).sum()), int((g.network == 0).sum())
        if not n or not k:
            continue
        ranks = rankdata(g.r)
        T += (ranks[(g.network == 1).to_numpy()].sum() - n * (n + k + 1) / 2) / (n + k + 1)
        V += n * k / 12 / (n + k + 1)
        w[g.index[g.network == 0]] = n / k
    o = df[df.network == 0].assign(w=w).sort_values("r")
    return T / np.sqrt(V), o.r.iloc[int(np.searchsorted(o.w.cumsum(), o.w.sum() / 2))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", type=Path, required=True)
    ap.add_argument("--only", default="s1,s2,s3", help="any of s1,s2,s3,s4,s5,s6 (s4 = round 6; s5 = round 7, connectivity-matched S4; s6 = round 8, connectivity x subtype eta-squared)")
    ap.add_argument("--epochs", type=int, default=30, help="S3 training epochs (fixed before the run)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pts, bags, y, classes, X = load(a.feats)
    F = np.stack([b.mean(0) for b in bags])
    print(f"{len(pts)} patients with slide features and subtype; {X.shape[1]} network genes in mRNA; classes {classes}")
    rng = np.random.default_rng(0)
    genes, lit, rand, matched, mr = gene_sets(X, rng)
    print(f"{len(lit)} literature modules with >= 3 genes")

    if "s1" in a.only:
        auc, lo, hi, p = s1(F, y)
        print(f"S1: macro AUC {auc:.3f} (95% CI {lo:.3f} to {hi:.3f}) -> {'PASS' if lo > 0.5 else 'FAIL'}")
        pd.DataFrame(p, index=pts, columns=classes).to_csv(OUT / "s1_oof.csv")
        if lo <= 0.5:
            return

    if "s2" in a.only:
        names = list(lit)
        r_lit = oof_r(F, scores(X, [lit[m] for m in names]), y)
        rows = [{"module": m, "kind": "literature", "size": len(lit[m]), "mean_pair_r": mr(lit[m]), "r": r} for m, r in zip(names, r_lit)]
        for kind, null in (("random", rand), ("matched", matched)):
            sets = [(m, s) for m in names for s in null[m]]
            r_null = oof_r(F, scores(X, [s for _, s in sets]), y)
            rows += [{"module": m, "kind": kind, "size": len(s), "mean_pair_r": mr(s), "r": r} for (m, s), r in zip(sets, r_null)]
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "s2_module_r.csv", index=False)
        for kind, label in (("random", "S2"), ("matched", "S2b")):
            p = mannwhitneyu(r_lit, df[df.kind == kind].r, alternative="greater").pvalue
            print(f"{label}: median r literature {np.median(r_lit):.3f} vs {kind} {df[df.kind == kind].r.median():.3f}, "
                  f"one-sided Mann-Whitney p = {p:.2g} -> {'PASS' if p < 0.05 else 'FAIL'}")

    if "s3" in a.only:
        names = list(lit)
        arms = {"none": None, "literature": scores(X, [lit[m] for m in names]),
                "random": scores(X, [rand[m][0] for m in names]),
                "reactome": scores(X, list(reactome_like(lit, genes, np.random.default_rng(0)).values()))}
        P = {}
        for arm, aux in arms.items():
            P[arm] = s3(bags, y, aux, a.epochs)
            pd.DataFrame(P[arm], index=pts, columns=classes).to_csv(OUT / f"s3_oof_{arm}.csv")
            print(f"S3 arm {arm}: macro AUC {macro_auc(y, P[arm]):.3f}", flush=True)
        rows = []
        for a1, a0 in (("literature", "random"), ("literature", "none"), ("literature", "reactome"), ("reactome", "random")):
            d, lo, hi, p = boot_diff(y, P[a1], P[a0])
            rows.append({"comparison": f"{a1} - {a0}", "diff": d, "ci_lo": lo, "ci_hi": hi, "p_one_sided": p})
            print(f"S3 {a1} - {a0}: {d:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), p = {p:.4f}")
        pd.DataFrame(rows).to_csv(OUT / "s3_comparisons.csv", index=False)

    if any(k in a.only for k in ("s4", "s5", "s6")):   # round 6: gene-level predictability, network genes vs SD-matched others
        m = pd.read_csv(DATA / "mrna_ov_tcga.csv").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
        m = m.loc[:, ~m.columns.duplicated()].apply(pd.to_numeric, errors="coerce").reindex(pts)
        m = m.loc[:, m.notna().all() & (m.std() > 0)]
        sd = m.std()
        dec = pd.qcut(sd.rank(method="first"), 10, labels=False)
        net = [g for g in X.columns if g in m.columns]
        others = dec.drop(net)
        null = []
        q5 = lambda v: pd.qcut(v.rank(method="first"), 5, labels=False)
        if "s5" in a.only or "s6" in a.only:   # round 7: bins = SD quintile x connectivity quintile
            A = ((m - m.mean()) / m.std()).to_numpy(np.float32)
            ref = rng.choice(A.shape[1], 2000, replace=False)
            conn = pd.Series(np.abs(A.T @ A[:, ref] / (len(A) - 1)).mean(1), index=m.columns)
            print(f"S5b: median connectivity network {conn[net].median():.3f} vs others {conn.drop(net).median():.3f}")
            dec = q5(sd) * 5 + q5(conn)
        if "s6" in a.only:   # round 8: bins = connectivity quintile x subtype eta-squared quintile
            yy = pd.Series(y, index=pts)
            eta = ((m.groupby(yy).transform("mean") - m.mean()) ** 2).sum() / ((m - m.mean()) ** 2).sum()
            print(f"S6: median subtype eta-squared network {eta[net].median():.3f} vs others {eta.drop(net).median():.3f}")
            dec = q5(conn) * 5 + q5(eta)
        others = dec.drop(net)
        short = 0
        for d, n in dec[net].value_counts().items():
            avail = others[others == d].index
            k = min(3 * n, len(avail))   # a bin can hold fewer than 3 matched genes per network gene
            short += 3 * n - k
            null += list(rng.choice(avail, k, replace=False))
        if short:
            print(f"matched null: {len(null)} genes for {len(net)} network genes ({short} short of 3 per gene)")
        genes4 = net + null
        r = oof_r(F, ((m[genes4] - m[genes4].mean()) / m[genes4].std()).to_numpy(), y)
        e = pd.read_csv(MODS / "gene_modules_edges.csv")
        wdeg = pd.concat([e.groupby("gene_a").articles.sum(), e.groupby("gene_b").articles.sum()], axis=1).fillna(0).sum(1)
        df = pd.DataFrame({"gene": genes4, "network": [1] * len(net) + [0] * len(null), "r": r,
                           "sd": sd[genes4].to_numpy(), "weighted_degree": wdeg.reindex(genes4).fillna(0).to_numpy(), "bin": dec[genes4].to_numpy()})
        if "s6" in a.only:   # S6b (reported): within-subtype expression, same genes
            W = m[genes4] - m[genes4].groupby(yy).transform("mean")
            df["r_within_subtype"] = oof_r(F, ((W - W.mean()) / W.std()).to_numpy(), y)
            df["eta2"] = eta[genes4].to_numpy()
            df["connectivity"] = conn[genes4].to_numpy()
            wn, wo = df[df.network == 1].r_within_subtype, df[df.network == 0].r_within_subtype
            print(f"S6b: within-subtype median r network {wn.median():.3f} vs matched others {wo.median():.3f}, "
                  f"one-sided Mann-Whitney p = {mannwhitneyu(wn, wo, alternative='greater').pvalue:.2g} (reported)")
        df.to_csv(OUT / ("s6_gene_r.csv" if "s6" in a.only else "s5_gene_r.csv" if "s5" in a.only else "s4_gene_r.csv"), index=False)
        rn, ro = df[df.network == 1], df[df.network == 0]
        p = mannwhitneyu(rn.r, ro.r, alternative="greater").pvalue
        test = "S6" if "s6" in a.only else "S5" if "s5" in a.only else "S4"
        print(f"{test}: median r network genes {rn.r.median():.3f} (n {len(rn)}) vs matched others {ro.r.median():.3f} "
              f"(n {len(ro)}), one-sided Mann-Whitney p = {p:.2g} -> {'PASS' if p < 0.05 else 'FAIL'}")
        z, w = stratified(df)   # full bins and short bins get the same say as in the network genes
        print(f"{test} bin-stratified: weighted median of the null {w:.3f}, van Elteren z = {z:.2f}, one-sided p = {norm.sf(z):.2g}")
        rho, p = spearmanr(rn.weighted_degree, rn.r, alternative="greater")
        print(f"S4b: Spearman(weighted degree, r) = {rho:.3f}, one-sided p = {p:.2g} -> {'PASS' if p < 0.05 else 'FAIL'}")
        R = rn[["weighted_degree", "r", "sd"]].rank().to_numpy()
        res = lambda v: v - np.polyval(np.polyfit(R[:, 2], v, 1), R[:, 2])
        rho, p = pearsonr(res(R[:, 0]), res(R[:, 1]), alternative="greater")
        print(f"S4c: partial Spearman (SD removed) = {rho:.3f}, one-sided p = {p:.2g} -> {'PASS' if p < 0.05 else 'FAIL'}")


if __name__ == "__main__":
    main()
