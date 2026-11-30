#!/usr/bin/env python3
"""Build the searchable findings / dictionary-group network page (the repo's index.html).

    python build_findings_explorer.py [--input_csv results/actionable_findings_extracted.csv]
                                      [--output_html ../nets/actionable_dictionary_group_network.html]
                                      [--skip-embed] [--workers 4]

Input: the CSV of 01_article_analysis.py. The engine is react_gpt.explorer: vis-network
graph, keyword search, and semantic search with all-MiniLM-L6-v2 embeddings baked into
the page (Transformers.js embeds the query in the browser). Copy the output to
../index.html to publish it.
"""
import argparse
from pathlib import Path

from react_gpt.explorer import build_explorer

from ovc_common import NETS_DIR, RESULTS_DIR

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_csv", type=Path, default=RESULTS_DIR / "actionable_findings_extracted.csv")
    ap.add_argument("--output_html", type=Path, default=NETS_DIR / "actionable_dictionary_group_network.html")
    ap.add_argument("--skip-embed", action="store_true", help="keyword search only (much faster)")
    ap.add_argument("--workers", type=int, default=1, help="parallel embedding workers")
    a = ap.parse_args()
    build_explorer(a.input_csv, a.output_html, a.skip_embed, a.workers)
