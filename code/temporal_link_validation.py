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
    def cv_score(cols):
        X = np.log1p(np.column_stack(cols))
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        return cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    struct = [scores["common_neighbours"], scores["adamic_adar"], scores["resource_allocation"]]
    popcols = [pop[iu], pop[ju], deg[iu], deg[ju]]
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


if __name__ == "__main__":
    main()
