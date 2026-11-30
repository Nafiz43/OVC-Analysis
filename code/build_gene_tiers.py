#!/usr/bin/env python3
"""Gene tiers from the papers: seed genes, then rings of genes linked to them. No LLM.

    python build_gene_tiers.py --genes my_genes.csv --seeds TP53,BRCA1,BRCA2
    python build_gene_tiers.py --genes my_genes.csv --seeds TP53,BRCA1 --unit paragraph --min-articles 3 --depth 2
    python build_gene_tiers.py --genes my_genes.csv --auto-seeds 10 --context "surviv|prognos"

Two genes are linked when they are named in the same sentence (or paragraph) in at
least --min-articles articles (the gene co-mention network). Then:
    T0 = the seed genes
    Tk = genes at network distance k from the seeds, ranked by how many articles link
         them to tier k-1 (--rank strength) or drawn at random (--rank random),
         keeping --per-tier genes per tier, for --depth tiers.
Building stops early when a ring has fewer than --per-tier genes.
--auto-seeds N picks the N genes named in the most articles (within --context text, if
given) instead of --seeds. Check auto seeds: with a broad gene list, clinical abbreviations
that are also gene symbols (HRD, CRS, DSS, ...) can win; drop them with --exclude.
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


def read_genes(path):
    return {g for g in pd.read_csv(path)["gene"].dropna().astype(str).str.strip()
            if len(g) > 1 and g not in AMBIGUOUS_SYMBOLS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, required=True, help='CSV with a "gene" column (the candidate genes)')
    seeds = ap.add_mutually_exclusive_group(required=True)
    seeds.add_argument("--seeds", help="comma-separated seed genes (T0)")
    seeds.add_argument("--auto-seeds", type=int, metavar="N", help="use the N most-named genes as seeds")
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
    else:
        seed_list = top_mentioned(texts, genes, a.auto_seeds, a.unit, a.context)
        print("auto seeds:", ", ".join(seed_list))
    genes |= set(seed_list)   # seeds always count, even if they are not in the gene list

    tiers, strength = tiers_from_pairs(co_mentions(texts, genes, a.unit, a.context),
                                       seed_list, a.min_articles, a.rank, a.per_tier, a.depth)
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
