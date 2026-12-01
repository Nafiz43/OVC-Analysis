"""All network genes in one model; a network metric decides how strongly each gene is shrunk.

    python weighted_network_model.py [--random-sets 30] [--unit sentence] [--min-articles 2] [--target pfs]

Every model gets the same genes (all eligible genes with at least one co-mention link) and the
clinical covariates (unpenalized). The model is an elastic-net Cox model (Coxnet, 90% ridge, 10%
lasso), because ~1,300 features are too many for the plain ridge Cox solver. Only the penalty per
gene differs:
    penalty factor = 1 / (0.1 + s),   s = the gene's percentile on the metric (0 = lowest, 1 = highest)
normalized to mean 1, so genes ranked high on the metric are shrunk up to ~10x less.
Compared models: clinical only; uniform (all genes, equal penalty); one per metric; and
--random-sets random weightings (shuffled percentiles) as the reference for "does this metric
weight genes better than chance?". Tier-based metrics (strength, in/out-degree) use distance rings
from the 10 default seeds; genes the seeds cannot reach get 0.
Other --target values: pfs and dss use the same Coxnet model; platinum and subtype use ridge
logistic regression (ROC AUC), with the penalty factor applied by column scaling.
Output: data/weighted_network_model[_<target>].csv and a printed table.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.model_selection import KFold

import build_tiers as bt
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

from survival_cv import DATA, HERE, Cohort

sys.path.insert(0, str(HERE.parent / "code"))
from build_gene_tiers import RANKS, gene_metrics, link_graph, shells  # noqa: E402


def penalty(scores, genes):
    s = (rankdata([scores.get(g, 0.0) for g in genes]) - 1) / max(len(genes) - 1, 1)
    pf = 1 / (0.1 + s)
    return dict(zip(genes, pf / pf.mean()))


L1_RATIO = 0.1   # mostly ridge, a little lasso; coordinate descent copes with ~1,300 features


def _prep(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def cv_weighted(co, genes, pf, n_alphas=12):
    """Out-of-fold C of an elastic-net Cox model (Coxnet) on gene features, each gene's penalty
    scaled by pf[gene], plus the clinical covariates with no penalty. The penalty strength is
    chosen per outer fold by an inner 3-fold CV over one shared alpha path."""
    X = pd.concat([o[[g for g in genes if g in o.columns]].add_suffix("_" + s) for o, s in co.omics], axis=1).fillna(0.0)
    X = X.loc[:, X.std() > 0]
    w = np.array([pf[c.rsplit("_", 1)[0]] for c in X.columns])
    X = pd.concat([X, co.clin.add_prefix("clin_")], axis=1).to_numpy()
    factor = np.r_[w, np.zeros(co.clin.shape[1])]
    y, cs = co.y, []
    model = lambda alphas=None: CoxnetSurvivalAnalysis(l1_ratio=L1_RATIO, penalty_factor=factor, alphas=alphas,
                                                       n_alphas=n_alphas, alpha_min_ratio=0.01, max_iter=20000)
    for r, rep in enumerate(co.folds):
        for tr, te in rep:
            Xtr, Xte = _prep(X[tr], X[te])
            alphas = model().fit(Xtr, y[tr]).alphas_          # one path per outer fold
            inner = list(KFold(3, shuffle=True, random_state=100 + r).split(tr))
            score = np.zeros(len(alphas))
            for i, j in inner:
                a_tr, a_te = _prep(X[tr[i]], X[tr[j]])
                m = model(alphas).fit(a_tr, y[tr[i]])
                score += [concordance_index_censored(y[tr[j]]["e"], y[tr[j]]["t"], m.predict(a_te, alpha=al))[0]
                          for al in m.alphas_]
            best = alphas[int(np.argmax(score))]
            m = model(alphas).fit(Xtr, y[tr])
            cs.append(concordance_index_censored(y[te]["e"], y[te]["t"], m.predict(Xte, alpha=best))[0])
    return np.array(cs)


def cv_weighted_clf(co, genes, pf):
    """Ridge logistic version for binary / subtype targets: same features, penalty scaled by pf."""
    X = pd.concat([o[[g for g in genes if g in o.columns]].add_suffix("_" + s) for o, s in co.omics], axis=1).fillna(0.0)
    X = X.loc[:, X.std() > 0]
    w = np.array([pf[c.rsplit("_", 1)[0]] for c in X.columns])
    X = pd.concat([X, co.clin.add_prefix("clin_")], axis=1).to_numpy()
    return np.array(co.cv_matrix(X, co.clin.shape[1], w))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--random-sets", type=int, default=30)
    ap.add_argument("--unit", default="sentence")
    ap.add_argument("--min-articles", type=int, default=2)
    ap.add_argument("--target", default="os")
    a = ap.parse_args()

    co = Cohort(("mRNA", "CNA"), clinical=True, target=a.target)
    vocab = bt.vocab(("mRNA", "CNA"))
    adj = link_graph(bt.pairs(a.unit, False, vocab), a.min_articles)
    genes = co.eligible(sorted(adj))
    m = gene_metrics(adj, shells(adj, bt.T0, 20))                  # every gene the seeds can reach
    import networkx as nx                                          # global metrics for every network gene
    G = nx.Graph((u, v, {"weight": w}) for u, nb in adj.items() for v, w in nb.items() if u < v)
    glob = {"degree": dict(G.degree()), "weighted_degree": dict(G.degree(weight="weight")),
            "betweenness": nx.betweenness_centrality(G, seed=0), "pagerank": nx.pagerank(G, weight="weight")}
    main_cc = G.subgraph(max(nx.connected_components(G), key=len))
    glob["eigenvector"] = nx.eigenvector_centrality_numpy(main_cc, weight="weight")
    print(f"{len(genes)} eligible network genes; {len(m)} reachable from the seeds")

    models = {"uniform (all genes, equal penalty)": {g: 1.0 for g in genes}}
    for name, key in RANKS.items():
        scores = glob[key] if key in glob else {g: m[g][key] for g in m}
        models[name] = penalty(scores, genes)
    rng = np.random.default_rng(0)
    rand = [penalty(dict(zip(genes, rng.permutation(len(genes)))), genes) for _ in range(a.random_sets)]

    jobs = list(models.values()) + rand
    fit = cv_weighted if co.kind == "surv" else cv_weighted_clf
    folds = Parallel(n_jobs=-1)(delayed(fit)(co, genes, pf) for pf in jobs)
    clin = co.cv_c([], True)   # clinical only: plain Cox (no penalized features), same folds
    C = [f.mean() for f in folds]
    ref = np.array(C[len(models):])
    uni = folds[0].reshape(-1, 5).mean(1)
    rows = [{"model": "clinical only", "C": clin}]
    for (name, _), c, f in zip(models.items(), C, folds):
        rows.append({"model": name, "C": c, "gain_vs_clinical": c - clin, "gain_vs_uniform": c - C[0],
                     "repeats_above_uniform": int((f.reshape(-1, 5).mean(1) > uni).sum()),
                     "pct_of_random_weightings": 100 * (ref < c).mean(),
                     "p_vs_random": ((ref >= c).sum() + 1) / (len(ref) + 1)})
    rows.append({"model": f"random weightings (median of {len(ref)})", "C": float(np.median(ref))})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / f"weighted_network_model{'' if a.target == 'os' else '_' + a.target}.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    best = df.iloc[2:-1].sort_values("C", ascending=False).iloc[0]
    print(f"\nWinner by C: {best['model']} (C {best['C']:.4f}, {best['gain_vs_clinical']:+.4f} vs clinical, "
          f"{best['gain_vs_uniform']:+.4f} vs uniform, beats {best['pct_of_random_weightings']:.0f}% of random weightings)")


if __name__ == "__main__":
    main()
