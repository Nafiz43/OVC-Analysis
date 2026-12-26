#!/usr/bin/env python3
"""New corpus as Markdown articles, so that every older script runs on it unchanged (set OVC_DATA_DIR to --out).

    python export_articles.py --corpus data/pubmed_corpus --genes data/genes_r26.csv --out data/pubmed_md --last-year 2024

Text is the text of gene_pairs.py (no Methods, tables or references). Gene tokens are rewritten to the symbol that
gene_pairs.py finds (IL-6 -> IL6, BRCA1-mutated -> BRCA1 -mutated), and tokens it rejects (GAPDH, F12, LPA, codons) are
written in lower case, so react_gpt.text.co_mentions gives exactly the pairs of gene_pairs.py (checked at the end).
Also writes uses.csv: which articles name TCGA, or GSE9891 or a resource that pools it, anywhere in the XML, references included.
"""
import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

from react_gpt.text import AMBIGUOUS_SYMBOLS, GENE_SYMBOL_RE, co_mentions

import gene_pairs as gp

ALL = set()
TCGA = re.compile(r"\bTCGA\b|Cancer Genome Atlas", re.I)
GSE = re.compile(r"GSE\s?9891|Tothill|Kaplan[- ]?Meier[- ]?plotter|\bKM[- ]?plotter|kmplot|CSIOVDB|curatedOvarianData|Oncomine|Australian Ovarian Cancer Study|\bAOCS\b", re.I)


def fix(m):
    t = m.group(0)
    if t in gp.TERMS:
        return t
    hit = gp.genes_in(t, gp.TERMS)
    if not hit:
        return t.lower() if t in ALL or "-" in t else t
    tail = " -" if t.endswith("-") else ""        # TNF-alpha: the gene must stay a token of its own
    if t.replace("-", "") in hit:
        return t.replace("-", "") + tail
    return " ".join(x if x in hit else x.lower() for x in t.split("-") if x) + tail


def init(all_genes, terms):          # workers that are not forked start with empty sets
    ALL.update(all_genes)
    gp.TERMS.update(terms)


def one(job):
    f, out, pmid, year, title = job
    root = ET.parse(f).getroot()
    raw = "".join(root.itertext())
    # one sentence per paragraph line: sentence limits stay those of gene_pairs.py
    body = "\n\n".join(" ".join(GENE_SYMBOL_RE.sub(fix, s).split()) for s in gp.split_units(gp.article_text(root)))
    out.write_text(f"**Publication Year:** {year}\n\n**Source File:** `{pmid}.xml`\n\n---\n\n{body}\n", encoding="utf-8")
    return pmid, year, int(bool(TCGA.search(raw))), int(bool(GSE.search(raw)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--genes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--last-year", type=int, default=2024)
    a = ap.parse_args()
    ALL.update(r["gene"].strip() for r in csv.DictReader(a.genes.open()))
    gp.TERMS.update(ALL - AMBIGUOUS_SYMBOLS - gp.CODONS - gp.NOT_GENES)
    md = a.out / "actionable-articles-preprocessed"
    md.mkdir(parents=True, exist_ok=True)
    jobs = [(a.corpus / "xml" / f"{r['pmcid']}.xml", md / f"{r['pmid']}.md", r["pmid"], int(r["year"]), r["article_name"])
            for r in csv.DictReader((a.corpus / "screening.csv").open())
            if r["include_exclude"] == "include" and r["downloaded"] == "yes" and int(r["year"]) <= a.last_year]
    extra = {f.name for f in md.glob("*.md")} - {j[1].name for j in jobs}
    if extra:   # later scripts read every file here, so an article of another export (a later year) would leak in
        raise SystemExit(f"{md} holds {len(extra)} article(s) outside this export, e.g. {min(extra)}; use a new --out folder")
    with Pool(initializer=init, initargs=(ALL, gp.TERMS)) as p:
        uses = p.map(one, jobs, 50)
    with (a.out / "uses.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["pmid", "year", "tcga", "gse9891"])
        w.writerows(uses)
    print(len(jobs), "articles; name TCGA", sum(u[2] for u in uses), "; name GSE9891 or a pooled resource", sum(u[3] for u in uses))
    want = {json.loads(l)["pmid"]: {tuple(p) for p in json.loads(l)["pairs"]} for l in (a.corpus / "pairs.jsonl").open()}
    files = sorted(md.glob("*.md"))
    got = {f.stem: set() for f in files}
    for p, arts in co_mentions([f.read_text(encoding="utf-8") for f in files], gp.TERMS).items():
        for i in arts:
            got[files[i].stem].add(p)
    bad = [k for k in got if got[k] != want[k]]
    print("articles whose pairs differ from pairs.jsonl:", len(bad), bad[:5])
    if bad:
        print(sorted(got[bad[0]] ^ want[bad[0]])[:10])


if __name__ == "__main__":
    main()
