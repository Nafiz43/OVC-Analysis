#!/usr/bin/env python3
"""Do stated causal edges (sign, direction) agree with tumour expression and copy number?

    python causal_edge_expression.py --causal causal_edges.csv --links links.csv --mrna mrna.csv --cna cna.csv

--causal  build_causal_gene_network.py output: source, target, sign (activates / inhibits / ...)
--links   co-mention links: gene_a, gene_b, articles
--mrna    patients x genes (first column patient id), e.g. z-scored mRNA
--cna     patients x genes copy number; column names may be "SYMBOL|ENSEMBL..." (first part used)
Tests (one-sided):
  sign       Pearson r(mRNA a, mRNA b) higher for activates than inhibits edges (Mann-Whitney)
  direction  sign x Spearman(CNA source, mRNA target) above the reverse direction (Wilcoxon
             signed-rank); pairs whose CNA profiles correlate above --coamp are dropped
  mechanism  |r| of links with a stated effect above links without one, matched on article-count
             quintiles (label shuffles inside strata)
Writes a JSON summary to --out (default: stdout only). Holm over the three p values.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon


def table(path):
    t = pd.read_csv(path, index_col=0)
    t.columns = [str(c).split("|")[0] for c in t.columns]
    t = t.T.groupby(level=0).mean().T      # duplicate symbols: mean
    t = t.apply(pd.to_numeric, errors="coerce")
    return t.groupby(level=0).mean()       # duplicate patients (several samples): mean


def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--causal", type=Path, required=True)
    ap.add_argument("--links", type=Path, required=True)
    ap.add_argument("--mrna", type=Path, required=True)
    ap.add_argument("--cna", type=Path, required=True)
    ap.add_argument("--coamp", type=float, default=0.5, help="drop pairs whose CNA profiles correlate above this")
    ap.add_argument("--shuffles", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    mrna, cna = table(a.mrna), table(a.cna)
    pts = mrna.index.intersection(cna.index)
    mrna, cna = mrna.loc[pts], cna.loc[pts]
    edges = pd.read_csv(a.causal)
    edges = edges[edges.sign.isin(["activates", "inhibits"])]
    edges = edges[edges.source.isin(mrna.columns) & edges.target.isin(mrna.columns)]
    r = lambda x, y: float(mrna[[x, y]].dropna().corr().iloc[0, 1])
    edges = edges.assign(r=[r(s, t) for s, t in zip(edges.source, edges.target)])
    res = {"patients": len(pts), "signed_edges_in_mrna": len(edges)}

    act, inh = edges.r[edges.sign == "activates"], edges.r[edges.sign == "inhibits"]
    res["sign"] = {"n_activates": len(act), "n_inhibits": len(inh), "median_r_activates": float(act.median()),
                   "median_r_inhibits": float(inh.median()), "activates_r_pos": float((act > 0).mean()),
                   "inhibits_r_neg": float((inh < 0).mean()),
                   "p": float(mannwhitneyu(act, inh, alternative="greater").pvalue) if len(act) and len(inh) else 1.0}

    d = []
    for s, t, sg in zip(edges.source, edges.target, edges.sign):
        if s not in cna.columns or t not in cna.columns:
            continue
        cc = cna[[s, t]].dropna()
        if len(cc) < 30 or cc[s].std() == 0 or cc[t].std() == 0 or abs(cc[s].corr(cc[t])) > a.coamp:
            continue
        k = 1 if sg == "activates" else -1
        f = k * spearmanr(cna[s], mrna[t], nan_policy="omit")[0]
        b = k * spearmanr(cna[t], mrna[s], nan_policy="omit")[0]
        d.append((s, t, sg, f, b))
    diff = np.array([x[3] - x[4] for x in d])
    res["direction"] = {"n": len(d), "mean_forward": float(np.mean([x[3] for x in d])) if d else None,
                        "mean_reverse": float(np.mean([x[4] for x in d])) if d else None,
                        "p": float(wilcoxon(diff, alternative="greater").pvalue) if len(d) >= 5 else 1.0}

    links = pd.read_csv(a.links)
    links = links[links.gene_a.isin(mrna.columns) & links.gene_b.isin(mrna.columns)].copy()
    causal = {frozenset(p) for p in zip(edges.source, edges.target)}
    links["causal"] = [frozenset(p) in causal for p in zip(links.gene_a, links.gene_b)]
    C = mrna.corr().abs()
    links["absr"] = [C.at[x, y] for x, y in zip(links.gene_a, links.gene_b)]
    links["stratum"] = pd.qcut(links.articles.rank(method="first"), 5, labels=False)
    obs = links.absr[links.causal].mean() - links.absr[~links.causal].mean()
    rng, hits = np.random.default_rng(a.seed), 0
    groups = [g.index.to_numpy() for _, g in links.groupby("stratum")]
    lab = links.causal.to_numpy().copy()
    pos = {i: k for k, i in enumerate(links.index)}
    absr = links.absr.to_numpy()
    for _ in range(a.shuffles):
        for g in groups:
            idx = [pos[i] for i in g]
            lab[idx] = rng.permutation(lab[idx])
        hits += absr[lab].mean() - absr[~lab].mean() >= obs
    res["mechanism"] = {"n_causal_links": int(links.causal.sum()), "n_other": int((~links.causal).sum()),
                        "mean_absr_causal": float(links.absr[links.causal].mean()),
                        "mean_absr_other": float(links.absr[~links.causal].mean()),
                        "p": (hits + 1) / (a.shuffles + 1)}

    for k, p in zip(["sign", "direction", "mechanism"], holm([res[k]["p"] for k in ["sign", "direction", "mechanism"]])):
        res[k]["p_holm"], res[k]["pass"] = p, p < 0.05
    text = json.dumps(res, indent=2)
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
