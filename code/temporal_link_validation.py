#!/usr/bin/env python3
"""Does the co-mention network from older papers predict the gene links of newer papers?

    python temporal_link_validation.py --genes my_genes.csv
    python temporal_link_validation.py --genes my_genes.csv --split-year 2021 --min-articles 3

The network is built only from articles published up to --split-year (same rules as
build_gene_tiers.py). Every pair of its genes that is NOT linked there is a candidate. A
candidate is a "new link" when articles published after --split-year name both genes in one
sentence in at least --min-articles articles. Candidates seen in exactly one later article are
left out (neither new nor absent). Each score ranks the candidates; reported per score:
ROC AUC, average precision, precision of the top 100, and lift (precision / base rate).
    common_neighbours, adamic_adar, resource_allocation   use the network structure
    pref_attachment (degree x degree), popularity (articles naming gene a x gene b)
                                                          baselines: popular genes link more
    popularity + structure   logistic regression on log popularity, log degrees and the three
                             structure scores, scored out of fold (5-fold CV over the candidates)
The network is useful for prediction when structure beats popularity, or adds to it
(popularity + structure above a logistic model on popularity alone).
Publication year: the "**Publication Year:**" line of the Markdown header, else a year in the
source file name; articles with no year (or a year after this one) are left out.
--bootstrap N: paired gene bootstrap (resample genes, weight each pair by the product of its genes'
counts) of AUC(popularity + structure) - AUC(popularity): 95% CI and one-sided p.
--string FILE (string_network.tsv from validate_gene_modules.py): the same comparison with
"pair is a known STRING interaction (experiments or databases >= 0.4)" as the label.
Output: <out>/temporal_links.csv (the scores table) and _top.csv (the 100 best candidates of the best score).
"""
import argparse
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from react_gpt.text import GENE_SYMBOL_RE, co_mentions
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from build_gene_tiers import read_genes
from ovc_common import HGSOC_DIR, MD_DIR

THIS_YEAR = date.today().year


def article_year(text):
    head = text[:3000]
    for pat in (r"\*\*Publication Year:\*\*\s*((?:19|20)\d\d)", r"\*\*Source File:\*\*\s*`(?:.*?[-_/])?((?:19|20)\d\d)[-_]"):
        m = re.search(pat, head)
        if m and 1900 < int(m.group(1)) <= THIS_YEAR:
            return int(m.group(1))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, required=True, help='CSV with a "gene" column')
    ap.add_argument("--exclude", default="")
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--unit", choices=["sentence", "paragraph"], default="sentence")
    ap.add_argument("--min-articles", type=int, default=2)
    ap.add_argument("--split-year", type=int, default=2022, help="last year of the 'older' papers")
    ap.add_argument("--out", type=Path, default=HGSOC_DIR)
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--strict", action="store_true", help="baseline also gets the pair's older co-mention count (0 or 1)")
    ap.add_argument("--string", type=Path, help="string_network.tsv cached by validate_gene_modules.py")
    a = ap.parse_args()

    genes = read_genes(a.genes) - {g.strip() for g in a.exclude.split(",")}
    texts, years = [], []
    for f in sorted(a.md_dir.glob("*.md")):
        t = f.read_text(encoding="utf-8", errors="ignore")
        y = article_year(t)
        if y:
            texts.append(t)
            years.append(y)
    old = np.array(years) <= a.split_year
    pairs = co_mentions(texts, genes, a.unit)
    n_old = {p: sum(old[i] for i in arts) for p, arts in pairs.items()}
    n_new = {p: len(arts) - n_old[p] for p, arts in pairs.items()}

    # network of the older papers
    linked = {p for p, c in n_old.items() if c >= a.min_articles}
    nodes = sorted({g for p in linked for g in p})
    ix = {g: i for i, g in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for u, v in linked:
        A[ix[u], ix[v]] = A[ix[v], ix[u]] = 1
    deg = A.sum(1)
    art = dict.fromkeys(nodes, 0)                    # older articles naming each gene
    for t, o in zip(texts, old):
        if o:
            for g in set(GENE_SYMBOL_RE.findall(t)) & set(nodes):
                art[g] += 1
    pop = np.array([art[g] for g in nodes], float)
    cn = A @ A
    aa = A @ np.diag(1 / np.log(np.maximum(deg, 2))) @ A
    ra = A @ np.diag(1 / np.maximum(deg, 1)) @ A

    iu, ju = np.triu_indices(len(nodes), 1)
    cand = A[iu, ju] == 0
    iu, ju = iu[cand], ju[cand]
    later = np.array([n_new.get((nodes[i], nodes[j]), 0) for i, j in zip(iu, ju)])
    keep = later != 1                                # one later article: undecided, left out
    iu, ju, y = iu[keep], ju[keep], (later[keep] >= a.min_articles).astype(int)
    scores = {"common_neighbours": cn[iu, ju], "adamic_adar": aa[iu, ju], "resource_allocation": ra[iu, ju],
              "pref_attachment": deg[iu] * deg[ju], "popularity": pop[iu] * pop[ju]}
    def cv_score(cols, lab=None):
        lab = y if lab is None else lab
        X = np.log1p(np.column_stack(cols))
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        return cross_val_predict(model, X, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]

    def gene_bootstrap(lab, s_new, s_old, n):
        """AUC(s_new) - AUC(s_old), its 95% CI and one-sided p over n gene resamples."""
        rng, diff = np.random.default_rng(0), []
        for _ in range(n):
            c = np.bincount(rng.integers(len(nodes), size=len(nodes)), minlength=len(nodes)).astype(float)
            w = c[iu] * c[ju]
            if lab[w > 0].min() == lab[w > 0].max():
                continue
            diff.append(roc_auc_score(lab, s_new, sample_weight=w) - roc_auc_score(lab, s_old, sample_weight=w))
        diff = np.array(diff)
        d = roc_auc_score(lab, s_new) - roc_auc_score(lab, s_old)
        return d, np.percentile(diff, 2.5), np.percentile(diff, 97.5), ((diff <= 0).sum() + 1) / (len(diff) + 1)
    struct = [scores["common_neighbours"], scores["adamic_adar"], scores["resource_allocation"]]
    popcols = [pop[iu], pop[ju], deg[iu], deg[ju]]
    if a.strict:   # stricter baseline: was the pair already named together once?
        popcols.append(np.array([n_old.get((nodes[i], nodes[j]), 0) for i, j in zip(iu, ju)], float))
    scores["popularity (logistic, CV)"] = cv_score(popcols)
    scores["popularity + structure (logistic, CV)"] = cv_score(popcols + struct)
    base = y.mean()
    rows = []
    for name, s in scores.items():
        top = np.argsort(-s, kind="stable")[:100]
        rows.append({"score": name, "auc": roc_auc_score(y, s), "avg_precision": average_precision_score(y, s),
                     "precision_top100": y[top].mean(), "lift_top100": y[top].mean() / base})
    df = pd.DataFrame(rows)
    print(f"{len(texts)} articles with a year ({int(old.sum())} up to {a.split_year}, {int((~old).sum())} after); "
          f"older network: {len(nodes)} genes, {len(linked)} links")
    print(f"{len(y):,} candidate pairs, {int(y.sum())} became links after {a.split_year} (base rate {base:.4%})")
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "temporal_links.csv", index=False)
    best = df.loc[df["auc"].idxmax(), "score"]
    top = np.argsort(-scores[best], kind="stable")[:100]
    pd.DataFrame({"gene_a": [nodes[i] for i in iu[top]], "gene_b": [nodes[j] for j in ju[top]],
                  best: scores[best][top], "later_articles": later[keep][top], "new_link": y[top]}
                 ).to_csv(a.out / "temporal_links_top.csv", index=False)
    print(f"-> {a.out / 'temporal_links.csv'}, temporal_links_top.csv (top 100 by {best})")
    tests = []
    if a.bootstrap:
        tests.append(("future literature links", y, scores["popularity + structure (logistic, CV)"], scores["popularity (logistic, CV)"]))
    if a.string:
        net = pd.read_csv(a.string, sep="\t")
        net = net[(net["escore"] >= 0.4) | (net["dscore"] >= 0.4)]
        known = {frozenset(p) for p in zip(net["a"], net["b"])}
        lab = np.array([frozenset((nodes[i], nodes[j])) in known for i, j in zip(iu, ju)], int)
        print(f"STRING label: {lab.sum()} of {len(lab):,} candidate pairs are known interactions ({lab.mean():.3%})")
        s_p, s_ps = cv_score(popcols, lab), cv_score(popcols + struct, lab)
        print(f"  AUC popularity {roc_auc_score(lab, s_p):.4f}, popularity + structure {roc_auc_score(lab, s_ps):.4f}, "
              f"resource allocation alone {roc_auc_score(lab, scores['resource_allocation']):.4f}")
        tests.append(("known STRING interactions", lab, s_ps, s_p))
    for name, lab, s1, s0 in tests:
        d, lo, hi, p = gene_bootstrap(lab, s1, s0, a.bootstrap or 2000)
        print(f"{name}: AUC gain from structure {d:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), one-sided p = {p:.4f}")


if __name__ == "__main__":
    main()
