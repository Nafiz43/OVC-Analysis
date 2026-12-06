#!/usr/bin/env python3
"""Data for the network explorer page: every linked gene, every co-mention link and the causal edges.

    python build_explorer_data.py [--page ../explorer/index.html]

The page computes tiers itself from the seed genes the user picks, so this writes only what does not
depend on the seeds: per gene the article count, module, degree, weighted degree, betweenness
(unweighted), PageRank (weighted) and eigenvector centrality (weighted, largest connected part);
all links as [gene a, gene b, articles]; the causal edges. Genes that the current page already places
keep their angle, so the default seeds draw the same plate. Other keys of the page data (modules,
STRING, candidate count) are kept. Replaces the JSON in <script id="d"> of --page.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd
from react_gpt.text import GENE_SYMBOL_RE

from ovc_common import CODE_DIR, MD_DIR

ROOT = CODE_DIR.parent
DATA_RE = re.compile(r"(<script[^>]*id=['\"]d['\"][^>]*>)(.*?)(</script>)", re.S)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--page", type=Path, default=ROOT / "explorer" / "index.html")
    ap.add_argument("--edges", type=Path, default=ROOT / "results/expression_and_subtype/modules_corpus4011/gene_modules_edges.csv")
    ap.add_argument("--modules", type=Path, default=ROOT / "results/expression_and_subtype/modules_corpus4011/gene_modules_genes.csv")
    ap.add_argument("--causal", type=Path, default=ROOT / "results/causal_network/causal_edges.csv")
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    a = ap.parse_args()

    html = a.page.read_text(encoding="utf-8")
    old = json.loads(DATA_RE.search(html).group(2))
    angle = {n["g"]: n["a"] for n in old["nodes"]}
    seeds = old.get("defaultSeeds") or old["seeds"]

    e = pd.read_csv(a.edges)
    G = nx.Graph()
    G.add_weighted_edges_from(e[["gene_a", "gene_b", "articles"]].itertuples(index=False))
    genes = set(G)
    arts = Counter()   # articles whose text names the gene symbol anywhere (as the page counted before)
    for f in sorted(a.md_dir.glob("*.md")):
        arts.update(set(GENE_SYMBOL_RE.findall(f.read_text(encoding="utf-8", errors="ignore"))) & genes)
    btw = nx.betweenness_centrality(G)
    pr = nx.pagerank(G, weight="weight")
    ev = nx.eigenvector_centrality_numpy(G.subgraph(max(nx.connected_components(G), key=len)), weight="weight")
    mod = pd.read_csv(a.modules).sort_values("membership", ascending=False).drop_duplicates("gene").set_index("gene").module
    nodes = [{"g": g, "a": angle.get(g), "articles": arts[g], "module": mod.get(g), "degree": G.degree(g),
              "weighted_degree": G.degree(g, weight="weight"), "betweenness": btw[g], "pagerank": pr[g],
              "eigenvector": ev.get(g, 0.0)} for g in sorted(genes)]
    c = pd.read_csv(a.causal)
    causal = [[r.source, r.target, r.sign, int(r.articles), int(r.experiment),
               None if pd.isna(r.first_year) else int(r.first_year), str(r.example)[:300]] for r in c.itertuples()]
    keep = {k: v for k, v in old.items() if k not in ("nodes", "edges", "ringSizes", "seeds", "linked", "links")}
    data = {**keep, "defaultSeeds": seeds, "linked": len(genes), "links": G.number_of_edges(), "nodes": nodes,
            "edges": [[u, v, int(w)] for u, v, w in G.edges(data="weight")], "causal": causal}
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    a.page.write_text(DATA_RE.sub(lambda m: m.group(1) + text + m.group(3), html, count=1), encoding="utf-8")
    print(f"{a.page.name}: {len(nodes)} genes ({sum(n['a'] is not None for n in nodes)} keep their angle), "
          f"{data['links']} links, {len(causal)} causal edges")


if __name__ == "__main__":
    main()
