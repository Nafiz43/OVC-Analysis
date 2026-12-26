#!/usr/bin/env python3
"""Forward-in-time test: do shared neighbours help rank gene pairs that become linked in the next two years?

    python forward_test.py --pairs data/pubmed_corpus/pairs.jsonl --out ../results/forward_test

For a cutoff c the model is trained on cutoff c-2 (its two-year outcomes are known at c), frozen, and
scored on every pair of network genes that is unlinked at c. Positive = named together in >= 2 articles
of (c, c+2]; zero or one later article is negative. Protocol: research log, round 29.
"""
import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = "TP53 BRCA1 BRCA2 PIK3CA KRAS ARID1A CCNE1 MYC NF1 RB1".split()
G = {}


def window(R, c):
    """Candidate pairs at cutoff c: features from articles <= c, labels from (c, c+2]."""
    gene, recent, prev, pair, last, later = Counter(), Counter(), Counter(), Counter(), {}, Counter()
    for r in R:
        y, ps = r["year"], [tuple(p) for p in r["pairs"]]
        if y <= c:
            gene.update(r["genes"])
            pair.update(ps)
            recent.update(r["genes"] if y > c - 2 else ())
            prev.update(r["genes"] if c - 4 < y <= c - 2 else ())
            for p in ps:
                last[p] = max(y, last.get(p, 0))
        elif y <= c + 2:
            later.update(ps)
    linked = [p for p, n in pair.items() if n >= 2]
    nodes = sorted({g for p in linked for g in p})
    ix, n = {g: i for i, g in enumerate(nodes)}, len(nodes)
    A, hist, age, Y = (np.zeros((n, n), np.float32) for _ in range(4))
    for M, d in ((A, {p: 1 for p in linked}), (hist, {p: 1 for p, k in pair.items() if k == 1}),
                 (age, {p: 1 / (1 + c - last[p]) for p, k in pair.items() if k == 1}), (Y, later)):
        for (a, b), v in d.items():
            if a in ix and b in ix:
                M[ix[a], ix[b]] = M[ix[b], ix[a]] = v
    deg = A.sum(1)
    col = lambda f: np.array([f[g] for g in nodes], np.float32)
    grow = np.log((col(recent) + 1) / (col(prev) + 1))
    i, j = np.triu_indices(n, 1)
    k = A[i, j] == 0
    i, j = i[k], j[k]
    f = []
    for v in (np.log1p(col(gene)), np.log1p(deg), np.log1p(col(recent)), grow):
        f += [np.minimum(v[i], v[j]), np.maximum(v[i], v[j])]
    f += [hist[i, j], age[i, j]]
    nb = [np.log1p(M[i, j]) for M in (A @ A, (A / np.log(np.maximum(deg, 2))) @ A, (A / np.maximum(deg, 1)) @ A)]
    return {"nodes": nodes, "i": i, "j": j, "y": (Y[i, j] >= 2).astype(np.int8), "later": Y[i, j], "hist": hist[i, j],
            "count": col(gene), "attention": np.column_stack(f), "neighbours": np.column_stack(f + nb), "links": len(linked)}


def last_of_ties(s):
    """True at the last position of each run of equal scores (s sorted): the only places a threshold can cut."""
    return np.r_[s[1:] != s[:-1], True]


def ap_hits(y, w, s, k=100):
    """Weighted average precision (tied scores form one step, as in scikit-learn) and weighted hits in the
    first k (ties in the given order). y, w and s are already sorted by falling score s."""
    tp, all_ = np.cumsum(w * y), np.cumsum(w)
    cut = last_of_ties(s) & (all_ > 0)
    first_k = np.minimum(all_, k) - np.minimum(all_ - w, k)      # the part of each weight that fits in the first k
    return (np.diff(tp[cut], prepend=0) * tp[cut] / all_[cut]).sum() / tp[-1], float((first_k * y).sum())


def init(g):
    """Give a worker the settings of the parent. Only forked workers have them already; macOS and Python 3.14 do not fork."""
    G.update(g)


def boot(seed):
    """One gene resample, the same genes in every window. Gain in mean AP and in total hits@100."""
    names, rng = G["genes"], np.random.default_rng(seed)
    c = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names)).astype(np.float64)
    d = []
    for W in G["windows"]:
        cw = c[W["gid"]]
        w = cw[W["i"]] * cw[W["j"]]
        r = [ap_hits(W["y"][o], w[o], s) for o, s in zip(W["order"], W["sorted"])]
        d.append((r[1][0] - r[0][0], r[1][1] - r[0][1]))
    return np.mean([x[0] for x in d]), np.sum([x[1] for x in d])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cutoffs", default="2018,2020,2022")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R = [json.loads(l) for l in a.pairs.open()]
    rows, strata, W = [], [], []
    for c in map(int, a.cutoffs.split(",")):
        tr, te = window(R, c - 2), window(R, c)
        tie, score = np.random.default_rng(0).permutation(len(te["y"])), {}
        te["order"], te["sorted"] = [], []
        for m in ("attention", "neighbours"):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(tr[m], tr["y"])
            s = score[m] = clf.decision_function(te[m])
            o = tie[np.argsort(-s[tie], kind="stable")]
            te["order"].append(o)
            te["sorted"].append(s[o])
            t = o[:100]
            rows.append({"window": f"{c + 1}-{c + 2}", "model": m, "train_pairs": len(tr["y"]), "train_positives": int(tr["y"].sum()),
                         "genes": len(te["nodes"]), "links": te["links"], "pairs": len(te["y"]), "positives": int(te["y"].sum()),
                         "average_precision": average_precision_score(te["y"], s), "hits_top100": int(te["y"][t].sum()),
                         "auc": roc_auc_score(te["y"], s)})
            N = np.array(te["nodes"])
            pd.DataFrame({"rank": range(1, 101), "gene_a": N[te["i"][t]], "gene_b": N[te["j"][t]], "prior_articles": te["hist"][t].astype(int),
                          "later_articles": te["later"][t].astype(int), "positive": te["y"][t]}).to_csv(a.out / f"top100_{c}_{m}.csv", index=False)
        med, cnt = np.median(te["count"]), te["count"]
        seed = np.isin(te["nodes"], SEEDS)
        for name, k in (("no prior mention", te["hist"] == 0), ("one prior mention", te["hist"] == 1),
                        ("both genes at or below the median article count", (cnt[te["i"]] <= med) & (cnt[te["j"]] <= med)),
                        ("no seed gene", ~seed[te["i"]] & ~seed[te["j"]])):
            y, r = te["y"][k], {"window": f"{c + 1}-{c + 2}", "stratum": name, "pairs": int(k.sum()), "positives": int(te["y"][k].sum())}
            for m, o in zip(score, te["order"]):
                if y.any():
                    r |= {f"ap_{m}": average_precision_score(y, score[m][k]), f"auc_{m}": roc_auc_score(y, score[m][k]),
                          f"hits_{m}": int(te["y"][o[k[o]][:100]].sum())}
            strata.append(r)
        W.append({k: te[k] for k in ("i", "j", "y", "order", "sorted", "nodes")})
    df, st = pd.DataFrame(rows), pd.DataFrame(strata)
    df.to_csv(a.out / "forward_test.csv", index=False)
    st.to_csv(a.out / "forward_strata.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.round(4).to_string(index=False), "\n\n", st.round(4).to_string(index=False), sep="")

    G["genes"] = sorted({g for w in W for g in w["nodes"]})
    gid = {g: k for k, g in enumerate(G["genes"])}
    for w in W:
        w["gid"] = np.array([gid[g] for g in w["nodes"]])
    G["windows"] = W
    with Pool(a.workers, init, (G,)) as p:
        B = np.array(p.map(boot, range(a.bootstrap), chunksize=10))
    P = df.pivot(index="window", columns="model")
    obs = [(P["average_precision"]["neighbours"] - P["average_precision"]["attention"]).mean(),
           (P["hits_top100"]["neighbours"] - P["hits_top100"]["attention"]).sum()]
    res = [{"test": t, "gain": g, "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5), "p_one_sided": ((b <= 0).sum() + 1) / (len(b) + 1)}
           for t, g, b in zip(("H27 mean average precision", "H28 total hits in top 100"), obs, B.T)]
    lo, hi = sorted(res, key=lambda r: r["p_one_sided"])
    lo["p_holm"] = min(1, 2 * lo["p_one_sided"])
    hi["p_holm"] = max(lo["p_holm"], hi["p_one_sided"])
    res = pd.DataFrame(res)
    res["pass"] = (res.p_holm < 0.05) & (res.ci_low > 0)
    res.to_csv(a.out / "forward_tests.csv", index=False)
    print("\n", res.round(5).to_string(index=False), sep="")


if __name__ == "__main__":
    # unit weights must reproduce scikit-learn
    q = np.random.default_rng(1)
    _y, _s = (q.random(500) < 0.1).astype(int), q.random(500)
    _o = np.argsort(-_s)
    assert abs(ap_hits(_y[_o], np.ones(500), _s[_o])[0] - average_precision_score(_y, _s)) < 1e-9
    assert ap_hits(_y[_o], np.ones(500), _s[_o])[1] == _y[_o][:100].sum()
    assert ap_hits(np.r_[np.zeros(99), 1, 1], np.r_[np.ones(99), 4, 1], np.arange(101, 0, -1))[1] == 1      # only one unit of weight 4 fits
    _w = q.integers(0, 4, 500)
    assert ap_hits(_y[_o], _w, _s[_o])[1] == np.repeat(_y[_o], _w)[:100].sum()
    for _t in (_s.round(1), np.zeros(500)):      # many ties, then only ties: any order inside a tie gives the same value
        _o = np.argsort(-_t)
        assert abs(ap_hits(_y[_o], _w[_o], _t[_o])[0] - average_precision_score(_y, _t, sample_weight=_w)) < 1e-9
    main()
