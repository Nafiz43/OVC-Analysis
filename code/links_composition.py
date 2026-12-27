#!/usr/bin/env python3
"""Co-expression of the literature links against rewired networks, after immune and stromal adjustment (research log, round 35).

    python links_composition.py --estimate DIR --rsem tcga_rsem_long.csv

The test of H30 and H30b on residuals: TCGA-OV expression of each gene regressed on both ESTIMATE scores. The primary scores use no gene
of the network, neither in the signatures nor in the ranking. Rewired networks keep the number of links of each gene (5 swaps per link).
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import shortlist_support as S
from shortlist_composition import raw, resid, scores

NETS = {"all articles": "modules_pubmed", "without TCGA articles": "modules_pubmed_notcga"}


def rewired(a):
    path, seed, cols = a
    d = pd.read_csv(path)
    H = nx.Graph(list(zip(d.gene_a, d.gene_b)))
    nx.double_edge_swap(H, nswap=5 * H.number_of_edges(), max_tries=10**7, seed=seed)
    ix = {g: n for n, g in enumerate(cols)}
    return np.array([(ix[u], ix[v]) for u, v in H.edges() if u in ix and v in ix], np.int32)


def main(a):
    com = pd.read_csv(a.estimate / "common_genes.txt", sep="\t", dtype=str)
    sym, e = dict(zip(com.GeneSymbol, com.EntrezID)), S.entrez()
    ids = {l.split("\t")[0].replace("Signature", "").lower(): {sym[g] for g in l.rstrip("\n").split("\t")[2:] if g in sym} for l in open(a.estimate / "SI_geneset.gmt")}
    R = raw("tcga", com, a.rsem)
    R, E, res = R[R.index.isin(com.EntrezID)], S.expression("tcga"), {}
    z = lambda d: np.c_[np.ones(len(d)), (d - d.mean()) / d.std()]
    for name, folder in NETS.items():
        path = S.SURV / folder / "gene_modules_edges.csv"
        d = pd.read_csv(path)
        genes = sorted(set(d.gene_a) | set(d.gene_b))
        cols = [g for g in genes if g in E and E[g].notna().all() and E[g].std() > 0]
        p = E.index.intersection(R.columns)
        cut = R.loc[~R.index.isin({e.get(g) for g in genes}), p]
        full, use = scores(R[p], ids), scores(cut, ids)
        X, ix = E.loc[p, cols].to_numpy(float), {g: n for n, g in enumerate(cols)}
        L = np.array([(ix[u], ix[v]) for u, v in zip(d.gene_a, d.gene_b) if u in ix and v in ix])
        with Pool(a.workers) as pool:
            null = pool.map(rewired, [(path, s, cols) for s in range(a.rewire)], chunksize=4)
        o = {"tumours": len(p), "links": len(L), "signature_genes_left": {k: int(cut.index.isin(v).sum()) for k, v in ids.items()},
             "score_vs_full_correlation": {k: float(np.corrcoef(use[k], full[k])[0, 1]) for k in ids}}
        for k, V in (("unadjusted", None), ("immune and stromal", z(use)), ("full signatures", z(full))):
            C = np.abs(np.corrcoef((X if V is None else resid(X, V, np.ones(len(X)))).T))
            obs, N = C[L[:, 0], L[:, 1]].mean(), np.array([C[q[:, 0], q[:, 1]].mean() for q in null])
            o[k] = {"links": obs, "rewired": N.mean(), "rewired_max": N.max(), "difference": obs - N.mean(), "p": ((N >= obs).sum() + 1) / (len(N) + 1)}
        res[name] = o
    ps = sorted((v["immune and stromal"]["p"], k) for k, v in res.items())
    res["holm"] = {ps[0][1]: min(1, 2 * ps[0][0]), ps[1][1]: max(min(1, 2 * ps[0][0]), ps[1][0])}
    (S.OUT / "links_composition.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimate", type=Path, required=True)
    ap.add_argument("--rsem", type=Path, required=True)
    ap.add_argument("--rewire", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    main(ap.parse_args())
