#!/usr/bin/env python3
"""Count how often each gene in a gene list is named across the preprocessed articles.

    python 02_gene_occurrence_finder.py                       # both default lists
    python 02_gene_occurrence_finder.py --genes my_genes.csv --out my_counts.csv

A mention is a case-sensitive match of the symbol with no letter or digit
directly before or after it (so "_ABCG2_" and "ABCG2-mediated" count) in any
code/data/actionable-articles-preprocessed/*.md file (output of 00_pdf_preprocessor.py).
Single-letter symbols (e.g. "T") are skipped: they match ordinary text.
Gene list CSVs need a "gene" column. Output CSV: gene, occurrence (sorted, highest first).
Defaults (code/data/HGSOCDATA/):
    "top prognostic mrna biomarkers.csv" -> gene_occurrences_prognostic.csv
    "top 5000 mrna.csv"                  -> gene_occurrences_top5000.csv
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from ovc_common import HGSOC_DIR, MD_DIR

DEFAULTS = [("top prognostic mrna biomarkers.csv", "gene_occurrences_prognostic.csv"),
            ("top 5000 mrna.csv", "gene_occurrences_top5000.csv")]


def count(genes, md_dir: Path) -> pd.DataFrame:
    pats = {g: re.compile(r"(?<![A-Za-z0-9])" + re.escape(g) + r"(?![A-Za-z0-9])") for g in dict.fromkeys(genes)}
    c = Counter()
    for md in md_dir.glob("*.md"):
        text = md.read_text(encoding="utf-8", errors="ignore")
        for g, pat in pats.items():
            if g in text:   # cheap pre-check before the regex
                c[g] += len(pat.findall(text))
    df = pd.DataFrame({"gene": list(dict.fromkeys(genes))})
    df["occurrence"] = df.gene.map(c).fillna(0).astype(int)
    return df.sort_values("occurrence", ascending=False, kind="stable")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, help="CSV with a 'gene' column")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    a = ap.parse_args()
    jobs = [(a.genes, a.out or a.genes.with_name(a.genes.stem + "_occurrences.csv"))] if a.genes else \
           [(HGSOC_DIR / i, HGSOC_DIR / o) for i, o in DEFAULTS]
    for src, dst in jobs:
        genes = [g for g in pd.read_csv(src)["gene"].dropna().astype(str).str.strip() if len(g) > 1]
        df = count(genes, a.md_dir)
        df.to_csv(dst, index=False)
        print(f"{src.name}: {len(genes)} genes, {int((df.occurrence > 0).sum())} mentioned -> {dst}")


if __name__ == "__main__":
    main()
