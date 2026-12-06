#!/usr/bin/env python3
"""Predict new gene links from the co-mention network or the causal (stated-effect) network.

    python causal_vs_comention_links.py --genes genes.csv --splits 2020-2025

For each split year x, two feature networks are built from articles up to x: co-mention (a link
needs --min-articles articles naming both genes in one sentence) and causal (a stated effect in
1+ article, direction ignored, from causal_sentences.csv of build_causal_gene_network.py).
Each predicts two targets:
  co-mention: unlinked pairs up to x; new = --min-articles later articles (exactly 1 left out);
  causal: the --edges links (the full-corpus links the extraction read) with no effect up to x;
          new = a stated effect in a later article.
Model: class-balanced logistic regression on popularity (articles naming each gene up to x) plus
degree, common neighbours, Adamic-Adar and resource allocation of the feature network, or of both
networks together (log1p),
5-fold out-of-fold AUC. Writes causal_vs_comention_links.csv and .png.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from react_gpt.text import GENE_SYMBOL_RE, co_mentions
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from build_gene_tiers import read_genes
from ovc_common import MD_DIR
from temporal_link_validation import article_year

ROOT = Path(__file__).resolve().parent.parent


def structure(links, nodes, ix):
    """Degree, common neighbours, Adamic-Adar and resource allocation over all node pairs."""
    A = np.zeros((len(nodes), len(nodes)))
    for u, v in links:
        if u in ix and v in ix:
            A[ix[u], ix[v]] = A[ix[v], ix[u]] = 1
    deg = A.sum(1)
    return A, deg, A @ A, A @ np.diag(1 / np.log(np.maximum(deg, 2))) @ A, A @ np.diag(1 / np.maximum(deg, 1)) @ A


def oof_auc(cols, y):
    X = np.log1p(np.column_stack(cols))
    p = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, required=True, help='CSV with a "gene" column')
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--causal", type=Path, default=ROOT / "results/causal_network/causal_sentences.csv")
    ap.add_argument("--edges", type=Path, default=ROOT / "results/expression_and_subtype/modules_corpus4011/gene_modules_edges.csv",
                    help="the co-mention links the causal extraction read (causal-target candidates)")
    ap.add_argument("--splits", default="2020-2025")
    ap.add_argument("--min-articles", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results/causal_network")
    a = ap.parse_args()

    genes = read_genes(a.genes)
    stems, texts, years = [], [], []
    for f in sorted(a.md_dir.glob("*.md")):
        t = f.read_text(encoding="utf-8", errors="ignore")
        if y := article_year(t):
            stems.append(f.stem); texts.append(t); years.append(y)
    years = np.array(years)
    pairs = co_mentions(texts, genes, "sentence")                       # pair -> article indices
    mentions = [set(GENE_SYMBOL_RE.findall(t)) & genes for t in texts]
    full_links = {tuple(sorted(p)) for p in zip(*pd.read_csv(a.edges)[["gene_a", "gene_b"]].T.values)}
    yr = dict(zip(stems, years))
    cs = pd.read_csv(a.causal, dtype={"article": str})
    cs["year"] = cs.article.map(yr)
    cs = cs.dropna(subset=["year"])
    causal_year = {}                                                     # pair -> years of its stated effects
    for s, t, y in zip(cs.source, cs.target, cs.year):
        if s != t:
            causal_year.setdefault(tuple(sorted((s, t))), []).append(int(y))
    print(f"{len(texts)} articles with a year; {len(full_links)} links read by the extraction; "
          f"{len(causal_year)} causal pairs ({sum(p in full_links for p in causal_year)} on links)")

    lo, hi = map(int, a.splits.split("-"))
    rows = []
    for x in range(lo, hi + 1):
        old = years <= x
        n_old = {p: int(old[arts].sum()) for p, arts in ((p, np.fromiter(v, int)) for p, v in pairs.items())}
        co_old = {p for p, c in n_old.items() if c >= a.min_articles}
        ca_old = {p for p, ys in causal_year.items() if min(ys) <= x}
        nodes = sorted({g for p in co_old for g in p})                   # genes of the older co-mention network
        ix = {g: i for i, g in enumerate(nodes)}
        art = dict.fromkeys(nodes, 0)
        for m, o in zip(mentions, old):
            if o:
                for g in m & ix.keys():
                    art[g] += 1
        pop = np.array([art[g] for g in nodes], float)
        feats = {"co-mention": structure(co_old, nodes, ix), "causal": structure(ca_old, nodes, ix)}

        iu, ju = np.triu_indices(len(nodes), 1)
        key = [(nodes[i], nodes[j]) for i, j in zip(iu, ju)]
        later = np.array([len(pairs.get(k, ())) - n_old.get(k, 0) for k in key])
        A_co = feats["co-mention"][0][iu, ju] > 0
        A_ca = feats["causal"][0][iu, ju] > 0
        targets = {
            "co-mention": ((~A_co) & (later != 1), later >= a.min_articles),
            "causal": (np.array([k in full_links for k in key]) & ~A_ca,
                       np.array([any(y > x for y in causal_year.get(k, ())) for k in key])),
        }
        for tname, (cand, lab) in targets.items():
            i, j, y = iu[cand], ju[cand], lab[cand].astype(int)
            base = [pop[i], pop[j]]
            r = {"split": x, "target": tname, "candidates": int(cand.sum()), "new": int(y.sum()),
                 "popularity": oof_auc(base, y)}
            for fname, (A, deg, cn, aa, ra) in feats.items():
                r[f"links_{fname}"] = int(A.sum() // 2)
                r[fname] = oof_auc(base + [deg[i], deg[j], cn[i, j], aa[i, j], ra[i, j]], y)
            r["both"] = oof_auc(base + [c for A, deg, cn, aa, ra in feats.values()
                                        for c in (deg[i], deg[j], cn[i, j], aa[i, j], ra[i, j])], y)
            rows.append(r)
            print(f"{x} target {tname:10s} {r['candidates']:>7,} pairs {r['new']:>4} new | popularity {r['popularity']:.3f} "
                  f"+co-mention {r['co-mention']:.3f} +causal {r['causal']:.3f} +both {r['both']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "causal_vs_comention_links.csv", index=False)
    for t, h in (("co-mention", "H15"), ("causal", "H16")):
        d = df[df.target == t]
        k = int((d.causal > d["co-mention"]).sum())
        print(f"{h} target {t}: causal features beat co-mention features in {k} of {len(d)} splits; "
              f"mean AUC causal {d.causal.mean():.3f}, co-mention {d['co-mention'].mean():.3f}, popularity {d.popularity.mean():.3f}")
    for t, h in (("co-mention", "H17a"), ("causal", "H17b")):
        d = df[df.target == t]
        print(f"{h} target {t}: both beat co-mention alone in {int((d.both > d['co-mention']).sum())} of {len(d)} splits; "
              f"mean AUC both {d.both.mean():.3f} (gain {(d.both - d['co-mention']).mean():+.4f})")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a_, t in zip(ax, ("co-mention", "causal")):
        d = df[df.target == t]
        a_.plot(d.split, d.popularity, "k:o", ms=3, label="popularity only")
        a_.plot(d.split, d["co-mention"], "-s", color="#1c7ed6", label="+ co-mention network features")
        a_.plot(d.split, d.causal, "-^", color="#c92a2a", label="+ causal network features")
        a_.plot(d.split, d.both, "--D", color="#5f3dc4", ms=4, label="+ both")
        a_.set_title(f"Predicting new {t} links")
        a_.set_xlabel("trained on papers up to this year, predicts links after it")
    ax[0].set_ylabel("AUC (5-fold, out of fold)")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out / "causal_vs_comention_links.png", dpi=160)
    print("->", a.out / "causal_vs_comention_links.csv", "and .png")


if __name__ == "__main__":
    main()
