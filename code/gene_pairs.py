#!/usr/bin/env python3
"""Gene mentions and same-sentence gene pairs per article, from the PMC XML of pubmed_corpus.py.

    python gene_pairs.py --corpus data/pubmed_corpus --genes data/genes_r26.csv

Text = title, abstract and body paragraphs (figure captions included). Methods sections (reagents,
suppliers, loading controls), tables, reference lists, back
matter and supplements are left out, so a cited title is never a co-mention. Output: pairs.jsonl,
one line per article: {pmid, year, genes: [...], pairs: [[a, b], ...]}.
"""
import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

from react_gpt.text import AMBIGUOUS_SYMBOLS, GENE_SYMBOL_RE, split_units

SKIP = {"table-wrap", "ref-list", "supplementary-material", "xref", "tex-math", "disp-formula", "fn", "fn-group"}
BLOCK = {"p", "title", "article-title", "sec", "list-item", "caption"}
CODONS = {a + b + c for a in "ACGTU" for b in "ACGTU" for c in "ACGTU"}
# Set on gene counts of articles up to 2018, before any pair outcome was computed:
# reference genes, then symbols that in these articles mostly name a medium, supplier, assay, lipid, statistic or cell type.
NOT_GENES = set("GAPDH ACTB HPRT1 TBP GUSB RPLP0 PPIA UBC".split()) | set(
    "F12 EMD NEB LPA CCK MAF MVD MIP MSC PI3 SP5 SP6 GPI PAM CA3 MIB1 RTCA LSR MUT PGC F11".split())
METHODS = re.compile(r"^\W*[\d.]*\s*(materials?|patients?|subjects?|experimental)?( and |, | & )?\s*(methods?|materials?|methodology|procedures?|section)\b", re.I)
TERMS, MAX_GENES, STRIP = set(), 10 ** 9, False


def is_methods(e):
    return e.tag == "sec" and ("method" in (e.get("sec-type") or "") or "materials" in (e.get("sec-type") or "")
                               or bool(METHODS.match("".join(e.find("title").itertext()) if e.find("title") is not None else "")))


def walk(e, out):
    """Text of e without the SKIP elements; block elements end with a blank line."""
    if e.tag not in SKIP and not is_methods(e):
        out.append(e.text or "")
        for k in e:
            walk(k, out)
            out.append(k.tail or "")
        if e.tag in BLOCK:
            out.append("\n\n")


def article_text(root):
    out = []
    for path in ("front/article-meta/title-group/article-title", "front/article-meta/abstract", "body"):
        for e in root.findall(path):
            walk(e, out)
    return re.sub(r"[‐‑‒–−]", "-", "".join(out))


def genes_in(s, terms):
    """Gene symbols in s: the whole token, else without hyphens (IL-6 -> IL6), else its parts (BRCA1-mutated, A-B)."""
    hit = set()
    for t in GENE_SYMBOL_RE.findall(s):
        if t in terms:
            hit.add(t)
        elif "-" in t:
            if STRIP:          # sensitivity: IL-6-induced -> IL6 (the locked rule misses it)
                t = t.rstrip("-")
            j = t.replace("-", "")
            hit |= {j} if j in terms and not t.endswith("-") and (len(j) > 2 or not STRIP) else {x for x in t.split("-") if len(x) > 2 and x in terms}
    return hit


def init(terms, max_genes, strip):
    """Settings for a worker. (An initializer TERMS.update would fill a copy when the worker is not forked.)"""
    global MAX_GENES, STRIP
    TERMS.update(terms)
    MAX_GENES, STRIP = max_genes, strip


def one(job):
    f, pmid, year = job
    root = ET.parse(f).getroot()
    genes, pairs = set(), set()
    for s in split_units(article_text(root)):
        h = genes_in(s, TERMS)
        genes |= h
        if len(h) <= MAX_GENES:
            pairs |= set(combinations(sorted(h), 2))
    return json.dumps({"pmid": pmid, "year": year, "genes": sorted(genes), "pairs": sorted(pairs)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--genes", type=Path, required=True)
    ap.add_argument("--max-genes", type=int, help="sensitivity: ignore sentences that name more genes (panel lists)")
    ap.add_argument("--strip-hyphen", action="store_true", help="sensitivity: also read IL-6-induced as IL6")
    a = ap.parse_args()
    global MAX_GENES, STRIP
    STRIP = a.strip_hyphen
    MAX_GENES = a.max_genes or MAX_GENES
    out = a.corpus / (f"pairs_max{a.max_genes}.jsonl" if a.max_genes else "pairs_strip.jsonl" if a.strip_hyphen else "pairs.jsonl")
    TERMS.update({r["gene"].strip() for r in csv.DictReader(a.genes.open())} - AMBIGUOUS_SYMBOLS - CODONS - NOT_GENES)
    jobs = [(a.corpus / "xml" / f"{r['pmcid']}.xml", r["pmid"], int(r["year"])) for r in csv.DictReader((a.corpus / "screening.csv").open())
            if r["include_exclude"] == "include" and r["downloaded"] == "yes"]
    with Pool(initializer=init, initargs=(TERMS, MAX_GENES, STRIP)) as p, out.open("w") as h:
        for line in p.imap(one, jobs, 50):
            h.write(line + "\n")
    print(len(jobs), "articles ->", out)


if __name__ == "__main__":
    T = {"BRCA1", "IL6", "CXCR4", "CD44", "HLA-A"}
    assert genes_in("BRCA1-mutated IL-6 and CXCR4-CD44, HLA-A", T) == T
    for t, w in (("Methods", 1), ("2. Materials and methods", 1), ("Patients and Methods", 1), ("Experimental Procedures", 1), ("Results", 0), ("Discussion", 0)):
        assert bool(METHODS.match(t)) == bool(w), t
    main()
