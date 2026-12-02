#!/usr/bin/env python3
"""Gene modules: groups of genes the papers discuss together. No LLM.

    python build_gene_modules.py --genes my_genes.csv
    python build_gene_modules.py --genes my_genes.csv --resolution 1.5 --bootstrap 200 --context "platinum|cisplatin"

Two genes are linked when they are named in the same sentence (or paragraph) in at least
--min-articles articles; the link weight is the number of those articles (the same network as
build_gene_tiers.py). Louvain community detection splits the network into modules: genes with
more and stronger links inside the module than to the rest. --resolution above 1 gives more,
smaller modules; below 1 fewer, larger ones.

Stability: the articles are resampled with replacement --bootstrap times; each time the network
and its modules are built again. For each module:
    stability    mean over resamples of the best Jaccard overlap with any resampled module
    stable       stability >= --stable (default 0.5)
and for each gene, membership = the fraction of resamples in which the gene is in the module that
best matches its own. Modules with fewer than --min-size genes are not reported.

Output (in --out, default code/data/HGSOCDATA/):
    <name>.json            {"M1": [genes...], ...}, largest module first
    <name>_modules.csv     one row per module: size, links inside, top genes, stability
    <name>_genes.csv       one row per gene: module, links inside its module, membership
    <name>_edges.csv       the network: gene_a, gene_b, articles (the input of validate_gene_modules.py)
"""
import argparse
import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np
from react_gpt.text import co_mentions

from build_gene_tiers import link_graph, read_genes
from ovc_common import HGSOC_DIR, MD_DIR


def graph(adj):
    G = nx.Graph()
    G.add_weighted_edges_from((u, v, w) for u, nb in adj.items() for v, w in nb.items() if u < v)
    return G


def modules(G, resolution=1.0, min_size=3, seed=0):
    """Louvain modules of G with at least min_size genes, largest first (ties by first gene)."""
    found = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    return sorted((set(m) for m in found if len(m) >= min_size), key=lambda m: (-len(m), min(m)))


def resample(pairs, n_docs, min_articles, rng):
    """Link network after drawing n_docs articles with replacement. A link needs min_articles
    distinct drawn articles; its weight counts repeated draws."""
    cnt = np.bincount(rng.integers(n_docs, size=n_docs), minlength=n_docs)
    adj = {}
    for (u, v), arts in pairs.items():
        c = cnt[list(arts)]
        if (c > 0).sum() >= min_articles:
            adj.setdefault(u, {})[v] = adj.setdefault(v, {})[u] = int(c.sum())
    return adj


def stability(mods, pairs, n_docs, min_articles, resolution, min_size, n_boot, seed=0):
    """(per-module mean best Jaccard, per-gene membership fraction) over n_boot resamples."""
    keep = {p: a for p, a in pairs.items() if len(a) >= min_articles}   # others can never pass
    rng = np.random.default_rng(seed)
    best = np.zeros((n_boot, len(mods)))
    member = {g: 0 for m in mods for g in m}
    for b in range(n_boot):
        boot = modules(graph(resample(keep, n_docs, min_articles, rng)), resolution, 1, seed=b)
        for k, m in enumerate(mods):
            jac = [len(m & x) / len(m | x) for x in boot]
            i = int(np.argmax(jac)) if jac else -1
            best[b, k] = jac[i] if jac else 0.0
            for g in (m & boot[i] if jac else ()):
                member[g] += 1
    return best.mean(0), {g: c / n_boot for g, c in member.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, required=True, help='CSV with a "gene" column (the candidate genes)')
    ap.add_argument("--exclude", default="", help="comma-separated symbols to skip")
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--unit", choices=["sentence", "paragraph"], default="sentence")
    ap.add_argument("--min-articles", type=int, default=2, help="articles needed to link two genes")
    ap.add_argument("--context", help='regex; only sentences/paragraphs that match count, e.g. "platinum|cisplatin"')
    ap.add_argument("--resolution", type=float, default=1.0, help="Louvain resolution; higher = smaller modules")
    ap.add_argument("--min-size", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=100, help="article resamples for the stability check (0 = skip)")
    ap.add_argument("--stable", type=float, default=0.5, help="stability needed to call a module stable")
    ap.add_argument("--out", type=Path, default=HGSOC_DIR)
    ap.add_argument("--name", default="gene_modules")
    a = ap.parse_args()

    genes = read_genes(a.genes) - {g.strip() for g in a.exclude.split(",")}
    files = sorted(a.md_dir.glob("*.md"))
    if not files:
        raise SystemExit(f"No Markdown articles in {a.md_dir}; run 00_pdf_preprocessor.py first.")
    pairs = co_mentions([f.read_text(encoding="utf-8", errors="ignore") for f in files], genes, a.unit, a.context)
    adj = link_graph(pairs, a.min_articles)
    G = graph(adj)
    mods = modules(G, a.resolution, a.min_size)
    q = nx.community.modularity(G, mods + [set(G) - set().union(*mods)], weight="weight")
    print(f"{len(files)} articles, {G.number_of_nodes()} linked genes, {G.number_of_edges()} links -> "
          f"{len(mods)} modules of >= {a.min_size} genes (modularity {q:.3f})")
    if a.bootstrap:
        stab, member = stability(mods, pairs, len(files), a.min_articles, a.resolution, a.min_size, a.bootstrap)
    else:
        stab, member = [float("nan")] * len(mods), {}

    a.out.mkdir(parents=True, exist_ok=True)
    names = [f"M{k}" for k in range(1, len(mods) + 1)]
    (a.out / f"{a.name}.json").write_text(json.dumps({n: sorted(m) for n, m in zip(names, mods)}, indent=1))
    inside = {g: sum(w for v, w in adj[g].items() if v in m) for m in mods for g in m}
    with open(a.out / f"{a.name}_modules.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["module", "size", "links_inside", "articles_inside", "top_genes", "stability", "stable"])
        for n, m, s in zip(names, mods, stab):
            sub = G.subgraph(m)
            top = sorted(m, key=lambda g: (-inside[g], g))[:8]
            w.writerow([n, len(m), sub.number_of_edges(), int(sub.size(weight="weight")), " ".join(top),
                        round(float(s), 3), bool(s >= a.stable)])
            print(f"{n:>4} {len(m):>4} genes  stability {s:.2f}  {' '.join(top)}")
    with open(a.out / f"{a.name}_genes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["module", "gene", "articles_inside", "membership"])
        for n, m in zip(names, mods):
            w.writerows([n, g, inside[g], round(member.get(g, float("nan")), 3)]
                        for g in sorted(m, key=lambda g: (-inside[g], g)))
    with open(a.out / f"{a.name}_edges.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gene_a", "gene_b", "articles"])
        w.writerows(sorted(((u, v, d["weight"]) for u, v, d in G.edges(data=True)), key=lambda e: -e[2]))
    if a.bootstrap:
        print(f"{sum(s >= a.stable for s in stab)} of {len(mods)} modules are stable (>= {a.stable})")
    print(f"-> {a.out / a.name}.json, _modules.csv, _genes.csv, _edges.csv")


if __name__ == "__main__":
    main()
