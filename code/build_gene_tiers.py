#!/usr/bin/env python3
"""Gene tiers from the papers: seed genes, then rings of genes linked to them. No LLM.

    python build_gene_tiers.py --genes my_genes.csv --seeds TP53,BRCA1,BRCA2
    python build_gene_tiers.py --genes my_genes.csv --seeds TP53,BRCA1 --unit paragraph --min-articles 3 --depth 2
    python build_gene_tiers.py --genes my_genes.csv --top-seeds 10 --context "surviv|prognos"
    python build_gene_tiers.py --genes my_genes.csv --random-seeds 10 --rng-seed 1

Two genes are linked when they are named in the same sentence (or paragraph) in at
least --min-articles articles (the gene co-mention network). Then:
    T0 = the seed genes
    Tk = genes at network distance k from the seeds, ranked by how many articles link
         keeping the --per-tier most important genes by --rank, for --depth tiers.
--rank (direction comes from the tiers: "in" = toward the seeds, "out" = away from them):
    strength (default)  articles linking the gene to the tier before
    in-degree           distinct genes of the tier before it links to
    out-degree          distinct genes of the tier after it links to (it leads further out)
    out-strength        articles linking it to the tier after
    degree, weighted-degree   links in the whole network (hubs)
    betweenness         lies on many shortest paths (bridges between gene groups)
    pagerank, eigenvector     linked to genes that are themselves well linked
    random              drawn at random (a control)
Building stops early when a ring has fewer than --per-tier genes.
Seeds (T0), choose one:
    --seeds A,B,C       a fixed list
    --top-seeds N       the N genes named in the most articles (only in --context text, if
                        given). Check them: with a broad gene list, clinical abbreviations
                        that are also gene symbols (HRD, CRS, DSS, ...) can win; drop them
                        with --exclude. (--auto-seeds is the old name.)
    --random-seeds N    N genes drawn at random (--rng-seed) from the genes that have at
                        least one link in the network, so tiers can grow from them. Repeat
                        with other --rng-seed values to get a random baseline.
Output (in --out, default code/data/HGSOCDATA/):
    <name>.json              {"T0": [...], "T1": [...]}
    <name>.csv               kept genes with every metric
    <name>_centrality.csv    every gene in the distance rings T0..T<depth>, with every metric
                             and the tier it was kept in (empty if not kept)
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from react_gpt.text import AMBIGUOUS_SYMBOLS, GENE_SYMBOL_RE, UNIT_SPLIT, co_mentions

from ovc_common import HGSOC_DIR, MD_DIR


# Ranking metrics for genes inside a tier. Direction comes from the tiers: "in" = links to the
# tier before (toward the seeds), "out" = links to the tier after (away from the seeds).
RANKS = {
    "strength":        "in_weight",     # articles linking the gene to the tier before (default)
    "in-degree":       "in_degree",     # distinct genes of the tier before it links to
    "out-degree":      "out_degree",    # distinct genes of the tier after it links to
    "out-strength":    "out_weight",    # articles linking it to the tier after
    "degree":          "degree",        # distinct linked genes in the whole network
    "weighted-degree": "weighted_degree",
    "betweenness":     "betweenness",   # how often it lies on shortest paths between other genes
    "pagerank":        "pagerank",      # linked to genes that are themselves well linked
    "eigenvector":     "eigenvector",
}
METRICS = ["degree", "weighted_degree", "in_degree", "in_weight", "out_degree", "out_weight",
           "within_degree", "betweenness", "pagerank", "eigenvector"]


def link_graph(pairs, min_articles):
    adj = defaultdict(Counter)
    for (u, v), arts in pairs.items():
        if len(arts) >= min_articles:
            adj[u][v] = adj[v][u] = len(arts)
    return adj


def shells(adj, seeds, depth):
    """Full distance rings around the seeds: [T0, T1, ..., T(depth+1)] (the extra one gives out-degree)."""
    out, placed, frontier = [set(seeds)], set(seeds), set(seeds)
    for _ in range(depth + 1):
        ring = {v for u in frontier for v in adj[u]} - placed
        if not ring:
            break
        out.append(ring)
        placed |= ring
        frontier = ring
    return out


def gene_metrics(adj, rings, with_global=True):
    """Per gene in the rings: tier index, local degrees toward the tiers before/after, and
    (with_global) betweenness, PageRank and eigenvector centrality on the whole link network."""
    m = {}
    for k, ring in enumerate(rings):
        prev = rings[k - 1] if k else set()
        nxt = rings[k + 1] if k + 1 < len(rings) else set()
        for g in ring:
            nb = adj[g]
            m[g] = {"tier": k, "degree": len(nb), "weighted_degree": sum(nb.values()),
                    "in_degree": sum(u in prev for u in nb), "in_weight": sum(w for u, w in nb.items() if u in prev),
                    "out_degree": sum(u in nxt for u in nb), "out_weight": sum(w for u, w in nb.items() if u in nxt),
                    "within_degree": sum(u in ring for u in nb)}
    if with_global and adj:
        import networkx as nx
        G = nx.Graph()
        G.add_weighted_edges_from((u, v, w) for u, nb in adj.items() for v, w in nb.items() if u < v)
        # ponytail: sampled betweenness (500 pivots, fixed seed) above 1000 genes; exact below
        bc = nx.betweenness_centrality(G, k=min(500, len(G)) if len(G) > 1000 else None, seed=0)
        pr = nx.pagerank(G, weight="weight")
        # Eigenvector centrality is defined per connected component; use the largest one
        # (genes outside it get 0).
        main = G.subgraph(max(nx.connected_components(G), key=len))
        ev = nx.eigenvector_centrality_numpy(main, weight="weight") if len(main) > 2 else {}
        for g in m:
            m[g].update(betweenness=bc.get(g, 0.0), pagerank=pr.get(g, 0.0), eigenvector=ev.get(g, 0.0))
    return m


def tiers_from_pairs(pairs, seeds, min_articles=2, rank="strength", per_tier=10, depth=3):
    """pairs: {(a, b): set of articles} from react_gpt.text.co_mentions.
    Tier k keeps the `per_tier` genes of distance ring k with the highest `rank` metric
    (see RANKS; "random" draws them). Building stops when a ring has fewer than per_tier genes.
    Returns ({"T0": seeds, "T1": [...], ...}, {gene: metrics} for every gene in the rings)."""
    adj = link_graph(pairs, min_articles)
    rings = shells(adj, seeds, depth)
    metrics = gene_metrics(adj, rings, with_global=rank in {"betweenness", "pagerank", "eigenvector"})
    tiers = {"T0": list(seeds)}
    for k in range(1, depth + 1):
        if k >= len(rings) or len(rings[k]) < per_tier:
            break
        if rank == "random":
            tiers[f"T{k}"] = random.Random(k).sample(sorted(rings[k]), per_tier)
        else:
            key = RANKS[rank]
            tiers[f"T{k}"] = sorted(rings[k], key=lambda v: (-metrics[v][key], v))[:per_tier]   # ties by name
    return tiers, metrics


def top_mentioned(texts, genes, n=10, unit="sentence", context=None):
    """The n genes named in the most articles (counting only units that match `context`)."""
    import re
    ctx = re.compile(context, re.I) if context else None
    c = Counter()
    for text in texts:
        found = set()
        for part in re.split(UNIT_SPLIT[unit], text):
            if not ctx or ctx.search(part):
                found |= set(GENE_SYMBOL_RE.findall(part)) & genes
        c.update(found)
    return sorted(c, key=lambda g: (-c[g], g))[:n]


def random_seeds(pairs, min_articles, n, rng_seed=0):
    """n genes drawn at random from those with at least one link of >= min_articles."""
    pool = sorted({g for (u, v), arts in pairs.items() if len(arts) >= min_articles for g in (u, v)})
    if len(pool) < n:
        raise SystemExit(f"Only {len(pool)} genes have a link; ask for fewer random seeds or lower --min-articles.")
    return random.Random(rng_seed).sample(pool, n)


def _fmt(x):
    return f"{x:.4g}" if isinstance(x, float) else x


def read_genes(path):
    return {g for g in pd.read_csv(path)["gene"].dropna().astype(str).str.strip()
            if len(g) > 1 and g not in AMBIGUOUS_SYMBOLS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, required=True, help='CSV with a "gene" column (the candidate genes)')
    seeds = ap.add_mutually_exclusive_group(required=True)
    seeds.add_argument("--seeds", help="comma-separated seed genes (T0)")
    seeds.add_argument("--top-seeds", "--auto-seeds", dest="top_seeds", type=int, metavar="N",
                       help="the N genes named in the most articles")
    seeds.add_argument("--random-seeds", type=int, metavar="N", help="N random genes that have at least one link")
    ap.add_argument("--rng-seed", type=int, default=0, help="random generator seed for --random-seeds")
    ap.add_argument("--exclude", default="", help="comma-separated symbols to skip, e.g. clinical abbreviations "
                    "that are also gene symbols (HRD,CRS,DSS)")
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--unit", choices=["sentence", "paragraph"], default="sentence")
    ap.add_argument("--min-articles", type=int, default=2, help="articles needed to link two genes")
    ap.add_argument("--context", help='regex; only sentences/paragraphs that match count, e.g. "surviv|prognos"')
    ap.add_argument("--rank", choices=[*RANKS, "random"], default="strength",
                    help="metric that picks the important genes of each tier (see the table above)")
    ap.add_argument("--per-tier", type=int, default=10)
    ap.add_argument("--depth", type=int, default=3, help="number of tiers after T0")
    ap.add_argument("--out", type=Path, default=HGSOC_DIR)
    ap.add_argument("--name", default="gene_tiers")
    a = ap.parse_args()

    genes = read_genes(a.genes) - {g.strip() for g in a.exclude.split(",")}
    files = sorted(a.md_dir.glob("*.md"))
    if not files:
        raise SystemExit(f"No Markdown articles in {a.md_dir}; run 00_pdf_preprocessor.py first.")
    texts = [f.read_text(encoding="utf-8", errors="ignore") for f in files]
    if a.seeds:
        seed_list = [g.strip() for g in a.seeds.split(",") if g.strip()]
        genes |= set(seed_list)   # fixed seeds always count, even if they are not in the gene list
    elif a.top_seeds:
        seed_list = top_mentioned(texts, genes, a.top_seeds, a.unit, a.context)
        print("top seeds (most articles):", ", ".join(seed_list))
    pairs = co_mentions(texts, genes, a.unit, a.context)
    if a.random_seeds:
        seed_list = random_seeds(pairs, a.min_articles, a.random_seeds, a.rng_seed)
        print(f"random seeds (rng {a.rng_seed}):", ", ".join(seed_list))

    tiers, _ = tiers_from_pairs(pairs, seed_list, a.min_articles, a.rank, a.per_tier, a.depth)
    adj = link_graph(pairs, a.min_articles)
    metrics = gene_metrics(adj, shells(adj, seed_list, a.depth))   # all metrics, for the tables
    kept = {g: t for t, gs in tiers.items() for g in gs}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps(tiers, indent=1))
    with open(a.out / f"{a.name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tier", "rank", "gene", *METRICS])
        for t, gs in tiers.items():
            w.writerows([t, i, g, *[_fmt(metrics.get(g, {}).get(c, "")) for c in METRICS]] for i, g in enumerate(gs, 1))
    with open(a.out / f"{a.name}_centrality.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gene", "ring", "kept_in_tier", *METRICS])
        for g, mm in sorted(metrics.items(), key=lambda x: (x[1]["tier"], -x[1]["in_weight"], x[0])):
            if mm["tier"] <= a.depth:
                w.writerow([g, f"T{mm['tier']}", kept.get(g, ""), *[_fmt(mm[c]) for c in METRICS]])
    for t, gs in tiers.items():
        print(t, ", ".join(gs))
    if len(tiers) - 1 < a.depth:
        print(f"Stopped after {len(tiers) - 1} tier(s): the next ring had fewer than {a.per_tier} genes.")
    print(f"-> {a.out / a.name}.json, .csv (kept genes) and _centrality.csv (every gene in rings T0..T{a.depth})")


if __name__ == "__main__":
    main()
