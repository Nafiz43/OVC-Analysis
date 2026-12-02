#!/usr/bin/env python3
"""Convert every PDF under code/data/papers/ into cleaned, numbered Markdown (1.md, 2.md, ...).

    python 00_pdf_preprocessor.py [--papers DIR] [--out DIR] [--workers 8] [--no-skip] [--no-dedup] [--debug]

The engine is react_gpt.preprocess (pymupdf4llm + OCR fallback for scanned PDFs on
macOS). It cleans the text (font garbage, page numbers, headers/footers, false table
rows) and cuts it at References, Acknowledgments, Funding and similar sections.
Each file starts with title, publication year and source file. _index.json keeps the
number of every PDF stable across runs; finished files are skipped.
Duplicates never reach the analysis: identical PDFs are skipped before conversion, and articles
with the same DOI, the same title or near-identical text are moved to <out>/_duplicates/
(log: <out>/_duplicates.csv). The analysis scripts read only <out>/*.md.
"""
import argparse
import logging
from pathlib import Path

from react_gpt.preprocess import convert_folder

from ovc_common import MD_DIR, PAPERS_DIR

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers", type=Path, default=PAPERS_DIR, help="folder searched recursively for PDFs")
    ap.add_argument("--out", type=Path, default=MD_DIR, help="folder for N.md files and _index.json")
    ap.add_argument("--no-skip", action="store_true", help="re-process PDFs even if output already exists")
    ap.add_argument("--workers", type=int, default=1, help="parallel conversion processes")
    ap.add_argument("--no-dedup", action="store_true", help="skip the duplicate check (not recommended)")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.debug else logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    convert_folder(a.papers, a.out, skip_existing=not a.no_skip, workers=a.workers, dedup=not a.no_dedup)
