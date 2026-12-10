#!/usr/bin/env python3
"""Pull the gene rows out of the SemMedDB MySQL dumps (round 27).

    python semmeddb_extract.py --dir /path/to/semmeddb

Reads semmedVER43_2024_R_PREDICATION.sql.gz and semmedVER43_2024_R_CITATIONS.sql.gz (the UMLS-licensed
downloads; never commit them) and writes, next to them:
  citations_year.tsv.gz    PMID, PYEAR
  predication_genes.tsv.gz PMID, PREDICATE, then CUI, NAME, SEMTYPE of subject and object, for every
                           predication with a gngm or aapp argument (the other argument is written as "-")
Prints the rows read, so the count can be checked against the 130,480,195 of the release notes.
"""
import argparse
import gzip
import re
from pathlib import Path

Q = r"'((?:[^'\\]|\\.)*)'"
PRED = re.compile(r"\(\d+,\d+,(?:'(\d*)'|NULL),'([A-Za-z_]*)'," + ",".join([Q, Q, r"'(\w*)'"]) + r",[^,]*,"
                  + ",".join([Q, Q, r"'(\w*)'"]) + ",")
CIT = re.compile(r"\('(\d+)',(?:" + Q + r"|NULL),(?:" + Q + r"|NULL),(?:" + Q + r"|NULL),(\d+|NULL)\)")
GENE_TYPES = {"gngm", "aapp"}


def inserts(path):
    with gzip.open(path, "rt", encoding="latin-1") as f:
        for line in f:
            if line.startswith("INSERT INTO"):
                yield line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    d = ap.parse_args().dir

    n = 0
    with gzip.open(d / "citations_year.tsv.gz", "wt") as out:
        for line in inserts(d / "semmedVER43_2024_R_CITATIONS.sql.gz"):
            for m in CIT.finditer(line):
                n += 1
                if m.group(5) != "NULL":
                    out.write(f"{m.group(1)}\t{m.group(5)}\n")
    print(f"CITATIONS: {n:,} rows read", flush=True)

    n = kept = 0
    with gzip.open(d / "predication_genes.tsv.gz", "wt") as out:
        for line in inserts(d / "semmedVER43_2024_R_PREDICATION.sql.gz"):
            for m in PRED.finditer(line):
                n += 1
                pmid, pred, sc, sn, st, oc, on, ot = m.groups()
                if pmid and (st in GENE_TYPES or ot in GENE_TYPES):
                    kept += 1
                    s = (sc, sn, st) if st in GENE_TYPES else ("-", "-", "-")
                    o = (oc, on, ot) if ot in GENE_TYPES else ("-", "-", "-")
                    out.write("\t".join((pmid, pred) + s + o).replace("\\'", "'") + "\n")
            if n and n % 10_000_000 < 50_000:
                print(f"  {n:,} predications read", flush=True)
    print(f"PREDICATION: {n:,} rows read, {kept:,} with a gngm or aapp argument", flush=True)


if __name__ == "__main__":
    main()
