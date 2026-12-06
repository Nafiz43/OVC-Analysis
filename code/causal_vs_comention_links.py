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
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from react_gpt.text import GENE_SYMBOL_RE, co_mentions
from scipy.sparse.csgraph import connected_components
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


SOCIOTECH = ["s_num_nodes", "s_avg_clustering_coef", "s_graph_density", "s_num_component", "s_weighted_mean_degree",
             "s_net_overlap", "t_graph_density", "t_num_dev_per_file", "t_num_dev_nodes", "t_num_file_nodes",
             "t_num_file_per_dev", "t_net_overlap", "st_num_dev"]


def sociotech(nodes, ix, pair_arts, mentions, win, cur, prev, min_links, causal_genes):
    """The 13 sociotechnical features of Ashok, Khan et al. (JSS 2026), per gene instead of per project.
    win: articles of the network window; cur / prev: articles of the latest and the previous period.
    Social = gene co-mention links (min_links articles in the window), technical = gene x article graph."""
    n = len(nodes)
    A, W, over = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for (u, v), arts in pair_arts:
        if u in ix and v in ix:
            c = int(win[arts].sum())
            if c >= min_links:
                i, j = ix[u], ix[v]
                A[i, j] = A[j, i] = 1
                W[i, j] = W[j, i] = c
                over[i, j] = over[j, i] = cur[arts].any() and prev[arts].any()
    deg = A.sum(1)
    tri = ((A @ A) * A).sum(1) / 2
    k2 = np.maximum(deg * (deg - 1), 1)
    comp = np.zeros(n)
    for g in range(n):
        nb = np.flatnonzero(A[g])
        if len(nb):
            comp[g] = connected_components(A[np.ix_(nb, nb)], directed=False)[0]
    t = np.zeros((n, 6))                                  # files, edges, devs, files cur, files prev
    devs = [set() for _ in range(n)]
    for a_, m in enumerate(mentions):
        if win[a_]:
            hit = [ix[g] for g in m if g in ix]
            for g in hit:
                t[g, 0] += 1; t[g, 1] += len(m); t[g, 3] += cur[a_]; t[g, 4] += prev[a_]
                devs[g] |= m
    t[:, 2] = [len(d) for d in devs]
    files, edges, ndev = t[:, 0], t[:, 1], t[:, 2]
    cg = np.array([g in causal_genes for g in nodes], float)
    return np.column_stack([
        deg, 2 * tri / k2, (deg + tri) / np.maximum((deg + 1) * deg / 2, 1), comp,
        W.sum(1) / np.maximum(deg, 1), over.sum(1),
        edges / np.maximum(files * ndev, 1), edges / np.maximum(files, 1), ndev, files,
        edges / np.maximum(ndev, 1), np.minimum(t[:, 3], t[:, 4]), A @ cg])


def pair_cols(F, i, j):
    """Orientation-free pair columns: min and max over the two genes of every feature column."""
    return list(np.minimum(F[i], F[j]).T) + list(np.maximum(F[i], F[j]).T)


def oof_pred(cols, y):
    X = np.log1p(np.column_stack(cols))
    return cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), X, y,
                             cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]


def oof_auc(cols, y):
    return roc_auc_score(y, oof_pred(cols, y))


def volume_test(runs, n_genes, n_boot=1000):
    """Mean over splits of AUC(model) - AUC(baseline), with a gene bootstrap (one resample of genes
    reweights the pairs of every split by the product of their genes' counts)."""
    def gain(w=None):
        d = [roc_auc_score(y, pm, sample_weight=None if w is None else w(i, j)) -
             roc_auc_score(y, pb, sample_weight=None if w is None else w(i, j))
             for i, j, y, pb, pm in runs if w is None or len(set(y[w(i, j) > 0])) == 2]
        return np.mean(d)
    rng, boot = np.random.default_rng(0), []
    for _ in range(n_boot):
        c = {g: k for g, k in zip(*np.unique(rng.choice(n_genes, n_genes), return_counts=True))}
        boot.append(gain(lambda i, j: np.array([c.get(a, 0) * c.get(b, 0) for a, b in zip(i, j)], float)))
    boot = np.array(boot)
    return gain(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), ((boot <= 0).sum() + 1) / (n_boot + 1)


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
    ap.add_argument("--dates", type=Path, help="article_dates.json of fetch_article_dates.py: adds the quarterly series")
    a = ap.parse_args()

    genes = read_genes(a.genes)
    stems, texts, years = [], [], []
    for f in sorted(a.md_dir.glob("*.md")):
        t = f.read_text(encoding="utf-8", errors="ignore")
        if y := article_year(t):
            stems.append(f.stem); texts.append(t); years.append(y)
    years = np.array(years)
    dates = json.loads(a.dates.read_text()) if a.dates else {}
    # quarter index year*4 + (month-1)//3, only when the dated year equals the article's year; else -1
    quarter = np.array([d[0] * 4 + (d[1] - 1) // 3 if (d := dates.get(s)) and len(d) >= 2 and d[0] == y else -1
                        for s, y in zip(stems, years)])
    if a.dates:
        print(f"{(quarter >= 0).sum()} articles with a quarter")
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

    pair_arts = [(p, np.fromiter(v, int)) for p, v in pairs.items()]
    lo, hi = map(int, a.splits.split("-"))
    rows, vol, vol_now = [], [], []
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
        feats = {"co-mention": structure(co_old, nodes, ix), "causal": structure(ca_old, nodes, ix),
                 "merged": structure(co_old | ca_old, nodes, ix)}
        ST = sociotech(nodes, ix, pair_arts, mentions, old, years == x, years == x - 1, a.min_articles,
                       {g for p in ca_old for g in p})
        QT = [sociotech(nodes, ix, pair_arts, mentions, quarter == q, quarter == q, quarter == q - 1, 1,
                        {g for p in ca_old for g in p}) for q in range((x - 1) * 4, x * 4 + 4)] if a.dates else []
        print(f"{x}: {len(ca_old - co_old)} of {len(ca_old)} causal pairs are new edges in the merged graph", flush=True)

        iu, ju = np.triu_indices(len(nodes), 1)
        key = [(nodes[i], nodes[j]) for i, j in zip(iu, ju)]
        nold = np.array([n_old.get(k, 0) for k in key])
        later = np.array([len(pairs.get(k, ())) for k in key]) - nold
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
            r["both"] = oof_auc(base + [c for k_, (A, deg, cn, aa, ra) in feats.items() if k_ != "merged"
                                        for c in (deg[i], deg[j], cn[i, j], aa[i, j], ra[i, j])], y)
            soc = pair_cols(ST, i, j)
            co = feats["co-mention"]
            struct5 = [co[1][i], co[1][j], co[2][i, j], co[3][i, j], co[4][i, j]]
            r["sociotech"] = oof_auc(base + soc, y)
            r["structure+sociotech"] = oof_auc(base + struct5 + soc, y)
            if a.dates:
                qs = [c for Q in QT for c in pair_cols(Q, i, j)]
                r["quarters"] = oof_auc(base + qs, y)
                r["structure+quarters"] = oof_auc(base + struct5 + qs, y)
            rows.append(r)
            if tname == "causal":   # round 20: structure beyond discussion volume (pair co-mentions before and after x)
                gi, gj = [nodes[k] for k in i], [nodes[k] for k in j]
                vol_now_cols = base + [nold[cand]]
                struct = [feats["co-mention"][1][i], feats["co-mention"][1][j]] + [m[i, j] for m in feats["co-mention"][2:]]
                for store, cols in ((vol, vol_now_cols + [later[cand]]), (vol_now, vol_now_cols)):
                    store.append((gi, gj, y, oof_pred(cols, y), oof_pred(cols + struct, y)))
            print(f"{x} target {tname:10s} {r['candidates']:>7,} pairs {r['new']:>4} new | popularity {r['popularity']:.3f} "
                  f"+co-mention {r['co-mention']:.3f} +causal {r['causal']:.3f} +both {r['both']:.3f} merged {r['merged']:.3f} sociotech {r['sociotech']:.3f} struct+soc {r['structure+sociotech']:.3f}", flush=True)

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

    for t, h in (("co-mention", "H19a"), ("causal", "H19b")):
        d = df[df.target == t]
        print(f"{h} target {t}: merged beats co-mention in {int((d.merged > d['co-mention']).sum())} of {len(d)} splits; "
              f"mean AUC merged {d.merged.mean():.3f} (gain {(d.merged - d['co-mention']).mean():+.4f})")
    for t, h in (("co-mention", "H20a"), ("causal", "H20b")):
        d = df[df.target == t]
        print(f"{h} target {t}: sociotechnical beats structure in {int((d.sociotech > d['co-mention']).sum())} of {len(d)} splits; "
              f"mean AUC popularity {d.popularity.mean():.3f}, + structure {d['co-mention'].mean():.3f}, "
              f"+ sociotechnical {d.sociotech.mean():.3f}, + both {d['structure+sociotech'].mean():.3f}")
    if a.dates:
        for t, h in (("co-mention", "H21a"), ("causal", "H21b")):
            d = df[df.target == t]
            g = d["structure+quarters"] - d["structure+sociotech"]
            print(f"{h} target {t}: structure + quarterly series beats structure + yearly sociotechnical in "
                  f"{int((g > 0).sum())} of {len(d)} splits, mean gain {g.mean():+.4f}; mean AUC yearly "
                  f"{d['structure+sociotech'].mean():.3f}, quarterly {d['structure+quarters'].mean():.3f}; "
                  f"alone: yearly {d.sociotech.mean():.3f}, quarterly {d.quarters.mean():.3f}")
    genes_all = sorted({g for run in vol for g in run[0] + run[1]})
    gidx = {g: k for k, g in enumerate(genes_all)}
    for name, runs, h in (("popularity + co-mentions before and after x", vol, "H18"),
                          ("popularity + co-mentions up to x (reported only)", vol_now, "   ")):
        runs = [([gidx[g] for g in gi], [gidx[g] for g in gj], y, pb, pm) for gi, gj, y, pb, pm in runs]
        aucs = [(roc_auc_score(y, pb), roc_auc_score(y, pm)) for _, _, y, pb, pm in runs]
        d, lo_, hi_, p = volume_test(runs, len(genes_all))
        print(f"{h} new causal links, baseline {name}: mean AUC {np.mean([b for b, _ in aucs]):.3f} -> "
              f"{np.mean([m for _, m in aucs]):.3f} with co-mention structure; gain {d:+.4f} "
              f"(95% CI {lo_:+.4f} to {hi_:+.4f}), one-sided p = {p:.4f}; higher in "
              f"{sum(m > b for b, m in aucs)} of {len(aucs)} splits")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a_, t in zip(ax, ("co-mention", "causal")):
        d = df[df.target == t]
        a_.plot(d.split, d.popularity, "k:o", ms=3, label="popularity only")
        a_.plot(d.split, d["co-mention"], "-s", color="#1c7ed6", label="+ co-mention network features")
        a_.plot(d.split, d.causal, "-^", color="#c92a2a", label="+ causal network features")
        a_.plot(d.split, d.both, "--D", color="#5f3dc4", ms=4, label="+ both (separate columns)")
        a_.plot(d.split, d.merged, ":v", color="#e8590c", ms=4, label="+ merged graph (causal edges added)")
        a_.set_title(f"Predicting new {t} links")
        a_.set_xlabel("trained on papers up to this year, predicts links after it")
    ax[0].set_ylabel("AUC (5-fold, out of fold)")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out / "causal_vs_comention_links.png", dpi=160)
    print("->", a.out / "causal_vs_comention_links.csv", "and .png")


if __name__ == "__main__":
    main()
