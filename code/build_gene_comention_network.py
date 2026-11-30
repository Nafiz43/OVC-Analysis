#!/usr/bin/env python3
"""Gene co-mention network from the preprocessed articles. No LLM, no API key.

    python build_gene_comention_network.py --genes my_genes.csv
    python build_gene_comention_network.py --genes my_genes.csv --unit paragraph --min-articles 3
    python build_gene_comention_network.py --genes my_genes.csv --context "surviv|prognos|hazard ratio"

Two genes are linked when they are named in the same sentence (or paragraph) in at
least --min-articles articles. The edge weight is that number of articles. With
--context, only sentences/paragraphs that match the regex count.
Input:  code/data/actionable-articles-preprocessed/*.md (from 00_pdf_preprocessor.py)
        and a gene list CSV with a "gene" column.
Output (in --out, default ../nets/):
    <name>_edges.csv   gene_a, gene_b, articles   (all edges that pass --min-articles)
    <name>_nodes.csv   gene, articles (co-mentioned with any gene), degree (genes with an edge)
    <name>.html        interactive network (the --max-edges strongest edges)
Gene symbols that are mostly acronyms in papers (HGS, CAT, SET, ...) and one-letter
symbols are skipped; see react_gpt.text.AMBIGUOUS_SYMBOLS.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import pandas as pd
from pyvis.network import Network
from react_gpt.text import AMBIGUOUS_SYMBOLS, co_mentions

from ovc_common import HGSOC_DIR, MD_DIR, NETS_DIR


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, default=HGSOC_DIR / "top 5000 mrna.csv", help='CSV with a "gene" column')
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--unit", choices=["sentence", "paragraph"], default="sentence")
    ap.add_argument("--min-articles", type=int, default=2, help="keep an edge only if this many articles support it")
    ap.add_argument("--context", help='regex; only sentences/paragraphs that match count, e.g. "surviv|prognos"')
    ap.add_argument("--max-edges", type=int, default=1500, help="strongest edges drawn in the HTML page (CSV has all)")
    ap.add_argument("--out", type=Path, default=NETS_DIR)
    ap.add_argument("--name", default="gene_comention_network")
    a = ap.parse_args()

    genes = {g for g in pd.read_csv(a.genes)["gene"].dropna().astype(str).str.strip()
             if len(g) > 1 and g not in AMBIGUOUS_SYMBOLS}
    files = sorted(a.md_dir.glob("*.md"))
    if not files:
        raise SystemExit(f"No Markdown articles in {a.md_dir}; run 00_pdf_preprocessor.py first.")
    texts = [f.read_text(encoding="utf-8", errors="ignore") for f in files]
    print(f"{len(texts)} articles, {len(genes)} genes, unit={a.unit}, context={a.context or 'any'}")

    pairs = co_mentions(texts, genes, a.unit, a.context)
    edges = sorted(((u, v, len(arts)) for (u, v), arts in pairs.items() if len(arts) >= a.min_articles),
                   key=lambda e: (-e[2], e[0], e[1]))
    if not edges:
        raise SystemExit("No edges pass --min-articles; lower it or use --unit paragraph.")
    gene_articles = {}   # articles in which the gene is co-mentioned with any other gene
    for (u, v), arts in pairs.items():
        for g in (u, v):
            gene_articles.setdefault(g, set()).update(arts)
    degree = Counter(g for u, v, _ in edges for g in (u, v))

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / f"{a.name}_edges.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gene_a", "gene_b", "articles"])
        w.writerows(edges)
    with open(a.out / f"{a.name}_nodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gene", "articles", "degree"])
        w.writerows(sorted(((g, len(gene_articles[g]), d) for g, d in degree.items()), key=lambda r: (-r[2], r[0])))

    shown = edges[: a.max_edges]
    net = Network(height="900px", width="100%", bgcolor="#ffffff", font_color="#222222", cdn_resources="in_line")
    net.barnes_hut(gravity=-6000, spring_length=160)
    shown_degree = Counter(g for u, v, _ in shown for g in (u, v))
    for g, d in shown_degree.items():
        net.add_node(g, label=g, size=8 + 3 * d ** 0.5, color="#6baed6",
                     title=f"{g}: {degree[g]} linked genes in total")
    for u, v, wgt in shown:
        net.add_edge(u, v, value=wgt, title=f"{u} - {v}: named together in {wgt} articles")
    net.write_html(str(a.out / f"{a.name}.html"), open_browser=False)
    print(f"{len(edges)} edges ({len(degree)} genes) -> {a.out / (a.name + '_edges.csv')}; "
          f"HTML shows the {len(shown)} strongest -> {a.out / (a.name + '.html')}")


if __name__ == "__main__":
    main()
