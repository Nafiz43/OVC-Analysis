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
         them to tier k-1 (--rank strength) or drawn at random (--rank random),
         keeping --per-tier genes per tier, for --depth tiers.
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
Output (in --out, default code/data/HGSOCDATA/): <name>.json ({"T0": [...], "T1": [...]})
and <name>.csv (tier, rank, gene, link_articles).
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


def tiers_from_pairs(pairs, seeds, min_articles=2, rank="strength", per_tier=10, depth=3):
    """pairs: {(a, b): set of articles} from react_gpt.text.co_mentions.
    Returns ({"T0": seeds, "T1": [...], ...}, {gene: link strength to the tier before})."""
    adj = defaultdict(Counter)
    for (u, v), arts in pairs.items():
        if len(arts) >= min_articles:
            adj[u][v] = adj[v][u] = len(arts)
    tiers, strength = {"T0": list(seeds)}, {}
    placed, frontier = set(seeds), set(seeds)
    for k in range(1, depth + 1):
        ring = {v for u in frontier for v in adj[u]} - placed      # every gene at distance k
        if len(ring) < per_tier:
            break
        score = {v: sum(adj[v][u] for u in frontier) for v in ring}
        if rank == "strength":
            tiers[f"T{k}"] = sorted(ring, key=lambda v: (-score[v], v))[:per_tier]   # ties broken by name
        else:
            tiers[f"T{k}"] = random.Random(k).sample(sorted(ring), per_tier)
        strength.update({g: score[g] for g in tiers[f"T{k}"]})
        placed |= ring
        frontier = ring
    return tiers, strength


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
    ap.add_argument("--rank", choices=["strength", "random"], default="strength")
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

    tiers, strength = tiers_from_pairs(pairs, seed_list, a.min_articles, a.rank, a.per_tier, a.depth)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps(tiers, indent=1))
    with open(a.out / f"{a.name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tier", "rank", "gene", "link_articles"])
        for t, gs in tiers.items():
            w.writerows([t, i, g, strength.get(g, "")] for i, g in enumerate(gs, 1))
    for t, gs in tiers.items():
        print(t, ", ".join(gs))
    if len(tiers) - 1 < a.depth:
        print(f"Stopped after {len(tiers) - 1} tier(s): the next ring had fewer than {a.per_tier} genes.")
    print(f"-> {a.out / (a.name + '.json')} and .csv")


if __name__ == "__main__":
    main()
