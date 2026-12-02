#!/usr/bin/env python3
"""Check gene modules (from build_gene_modules.py) against known biology and independent data.

    python validate_gene_modules.py --modules data/HGSOCDATA/gene_modules.json
    python validate_gene_modules.py --modules data/HGSOCDATA/gene_modules.json --expr mrna.csv --random 500

Every test has a random baseline:
    STRING links     Fraction of the co-mention links that STRING also has from experiments or
                     curated databases (score >= --string-score in either channel). STRING's
                     text-mining channel is left out, because it is built from co-mention too.
                     Baseline: --rewire degree-preserving rewirings of the same network.
    Reactome         Per module: hypergeometric test against every Reactome pathway of 5-500 genes,
                     with the network genes as background, BH-corrected inside the module.
                     Baseline: --random random gene sets of the same size from the network genes;
                     p = share of random sets whose best q is as low or lower.
    Co-expression    (with --expr) Whole network: mean |r| over the links vs the rewired networks
                     (also without same-family links such as COL1A1-COL1A2). Per module: mean Pearson r over all gene pairs in the expression
                     table. Baseline: --random random sets of the same size, matched on literature
                     frequency (same mix of weighted-degree quintiles); p = share with r as high.
BH correction over modules is applied to the Reactome and co-expression p values.
Only gene symbols are sent to STRING; the Reactome gene sets are downloaded once (cached in --cache).

Output: <modules stem>_validation.csv (one row per module) and a printed summary.
--expr: CSV with one row per sample and one column per gene (the first column is the sample id).
"""
import argparse
import io
import json
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom

STRING_API = "https://string-db.org/api/tsv"
REACTOME_GMT = "https://reactome.org/download/current/ReactomePathways.gmt.zip"
UA = {"User-Agent": "gene-module-validation"}   # the default Python agent gets 403


def _post(url, data):
    body = urllib.parse.urlencode(data).encode()
    return urllib.request.urlopen(urllib.request.Request(url, data=body, headers=UA), timeout=300).read().decode()


def string_links(genes, cache, min_score):
    """Known links among genes: STRING experiments or database score >= min_score (symbols as given)."""
    f = cache / "string_network.tsv"
    if not f.exists():
        ids = pd.read_csv(io.StringIO(_post(f"{STRING_API}/get_string_ids", {
            "identifiers": "\r".join(sorted(genes)), "species": 9606, "limit": 1, "echo_query": 1,
            "caller_identity": "gene-module-validation"})), sep="\t")
        net = pd.read_csv(io.StringIO(_post(f"{STRING_API}/network", {
            "identifiers": "\r".join(ids["stringId"]), "species": 9606, "required_score": 150,
            "caller_identity": "gene-module-validation"})), sep="\t")
        name = dict(zip(ids["stringId"], ids["queryItem"]))
        net["a"], net["b"] = net["stringId_A"].map(name), net["stringId_B"].map(name)
        net.dropna(subset=["a", "b"]).to_csv(f, sep="\t", index=False)
    net = pd.read_csv(f, sep="\t")
    net = net[(net["escore"] >= min_score) | (net["dscore"] >= min_score)]
    return {frozenset(p) for p in zip(net["a"], net["b"])}


def reactome_sets(cache):
    f = cache / "ReactomePathways.gmt"
    if not f.exists():
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(urllib.request.Request(REACTOME_GMT, headers=UA), timeout=300).read()))
        f.write_bytes(z.read(z.namelist()[0]))
    return {p[0]: set(p[2:]) for p in (line.rstrip("\n").split("\t") for line in open(f)) if len(p) > 2}


def edge_precision(G, known):
    return np.mean([frozenset(e) in known for e in G.edges()])


def best_q(members, M, K, N):
    """Lowest BH q over pathways for a 0/1 member vector; also the index of that pathway."""
    n = members.sum()
    k = members @ M
    p = hypergeom.sf(k - 1, N, K, n)
    q = false_discovery_control(p)
    i = int(np.argmin(q))
    return q[i], i, int(k[i])


def mean_r(C, idx):
    sub = C[np.ix_(idx, idx)]
    return (sub.sum() - len(idx)) / (len(idx) * (len(idx) - 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modules", type=Path, required=True, help="<name>.json from build_gene_modules.py")
    ap.add_argument("--edges", type=Path, help="default: <name>_edges.csv next to --modules")
    ap.add_argument("--expr", type=Path, help="expression CSV (samples x genes) for the co-expression test")
    ap.add_argument("--random", type=int, default=500, help="random gene sets per module")
    ap.add_argument("--rewire", type=int, default=100, help="rewired networks for the STRING baseline")
    ap.add_argument("--string-score", type=float, default=0.4)
    ap.add_argument("--cache", type=Path, help="download cache (default: next to --modules)")
    a = ap.parse_args()

    mods = json.loads(a.modules.read_text())
    stem = a.modules.with_suffix("")
    edges = pd.read_csv(a.edges or f"{stem}_edges.csv")
    G = nx.Graph()
    G.add_weighted_edges_from(edges[["gene_a", "gene_b", "articles"]].itertuples(index=False))
    genes = sorted(G)
    cache = a.cache or a.modules.parent
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = {m: {"module": m, "size": len(gs)} for m, gs in mods.items()}

    # 1. STRING: whole network vs degree-preserving rewirings, then per module (links inside it)
    known = string_links(genes, cache, a.string_score)
    real = edge_precision(G, known)
    rew, rewired = [], []
    for i in range(a.rewire):
        H = G.copy()
        nx.double_edge_swap(H, nswap=5 * H.number_of_edges(), max_tries=10**7, seed=i)
        rew.append(edge_precision(H, known))
        rewired.append(list(H.edges()))
    rew = np.array(rew)
    print(f"STRING (experiments or databases, >= {a.string_score}): {real:.1%} of {G.number_of_edges()} links; "
          f"rewired {rew.mean():.1%} (max {rew.max():.1%}); {real / rew.mean():.1f}x; "
          f"p = {((rew >= real).sum() + 1) / (len(rew) + 1):.3f}")
    for m, gs in mods.items():
        sub = G.subgraph(gs)
        rows[m]["string_links_inside"] = round(edge_precision(sub, known), 3) if sub.number_of_edges() else np.nan

    # 2. Reactome enrichment vs random modules of the same size
    sets = {k: v & set(genes) for k, v in reactome_sets(cache).items()}
    sets = {k: v for k, v in sets.items() if 5 <= len(v) <= 500}
    bg = sorted(set().union(*sets.values()))
    pos = {g: i for i, g in enumerate(bg)}
    names = list(sets)
    M = np.zeros((len(bg), len(names)), dtype=np.int32)
    for j, k in enumerate(names):
        M[[pos[g] for g in sets[k]], j] = 1
    K, N = M.sum(0), len(bg)
    null = {}
    for m, gs in mods.items():
        v = np.zeros(N, dtype=np.int32)
        v[[pos[g] for g in gs if g in pos]] = 1
        n = int(v.sum())
        if n < 3:
            continue
        q, i, k = best_q(v, M, K, N)
        if n not in null:
            null[n] = []
            for _ in range(a.random):
                r = np.zeros(N, dtype=np.int32)
                r[rng.choice(N, n, replace=False)] = 1
                null[n].append(best_q(r, M, K, N)[0])
        rows[m].update(reactome_best=names[i] if k else "", reactome_overlap=f"{k}/{n}", reactome_q=q,
                       reactome_p_vs_random=(np.sum(np.array(null[n]) <= q) + 1) / (a.random + 1))

    # 3. Co-expression vs random sets matched on literature frequency
    if a.expr:
        X = pd.read_csv(a.expr, index_col=0)
        X = X.loc[:, [g for g in genes if g in X.columns]].apply(pd.to_numeric, errors="coerce")
        X = X.loc[:, X.std() > 0]
        cols = list(X.columns)
        C = np.nan_to_num(X.corr().to_numpy())
        ci = {g: i for i, g in enumerate(cols)}
        # whole network: mean |r| over the links vs the same rewired networks (all links, and
        # without same-family links, whose symbols share the first 3 characters)
        A = np.abs(C)
        for label, keep in (("all links", lambda u, v: True), ("no same-family links", lambda u, v: u[:3] != v[:3])):
            mean_r = lambda E: np.mean([A[ci[u], ci[v]] for u, v in E if u in ci and v in ci and keep(u, v)])
            real_r, null_r = mean_r(G.edges()), np.array([mean_r(E) for E in rewired])
            print(f"Co-expression, {label}: mean |r| {real_r:.3f}; rewired {null_r.mean():.3f} (max {null_r.max():.3f}); "
                  f"p = {((null_r >= real_r).sum() + 1) / (len(null_r) + 1):.3f}")
        wdeg = pd.Series(dict(G.degree(weight="weight")))[cols]
        quint = pd.qcut(wdeg.rank(method="first"), 5, labels=False).to_numpy()
        pools = [np.flatnonzero(quint == b) for b in range(5)]
        for m, gs in mods.items():
            idx = [ci[g] for g in gs if g in ci]
            if len(idx) < 3:
                continue
            r = mean_r(C, idx)
            mix = np.bincount(quint[idx], minlength=5)
            rnd = np.array([mean_r(C, np.concatenate([rng.choice(pools[b], c, replace=False)
                                                       for b, c in enumerate(mix) if c]))
                            for _ in range(a.random)])
            rows[m].update(coexpr_genes=len(idx), coexpr_r=r, coexpr_random_r=rnd.mean(),
                           coexpr_p_vs_random=((rnd >= r).sum() + 1) / (a.random + 1))

    df = pd.DataFrame(rows.values())
    for col in ("reactome_p_vs_random", "coexpr_p_vs_random"):
        if col in df:
            ok = df[col].notna()
            df.loc[ok, col.replace("_p_", "_q_")] = false_discovery_control(df.loc[ok, col])
    out = Path(f"{stem}_validation.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 50)
    print(df.round(3).to_string(index=False))
    for col, label in (("reactome_q_vs_random", "Reactome"), ("coexpr_q_vs_random", "co-expression")):
        if col in df:
            print(f"{label}: {(df[col] < 0.05).sum()} of {df[col].notna().sum()} modules beat random sets (q < 0.05)")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
