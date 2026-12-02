"""Literature gene tiers for the survival tools, using the gene vocabulary of the cohort tables.

The tier builder itself is code/build_gene_tiers.py (also usable on its own, without
cohort data). This file adds what the survival scripts need: the candidate genes are
the symbols present in the omics tables, and the network is cached per setting so the
32-variant grid builds each co-mention network only once.

    python build_tiers.py          (prints the default tiers; --save writes data/literature_tiers.json)
"""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

from survival_cv import DATA, HERE, OMIC_FILES

sys.path.insert(0, str(HERE.parent / "code"))
from build_gene_tiers import tiers_from_pairs, top_mentioned  # noqa: E402
from react_gpt.text import AMBIGUOUS_SYMBOLS, co_mentions  # noqa: E402

T0 = ["TP53", "BRCA1", "BRCA2", "PIK3CA", "KRAS", "ARID1A", "CCNE1", "MYC", "NF1", "RB1"]
PROG = r"surviv|prognos|hazard ratio|mortality|recurrence|relapse|outcome"   # the "survival text" context
# Markdown articles from code/00_pdf_preprocessor.py (OVC_DATA_DIR overrides code/data, as in code/ovc_common.py)
MD_DIR = Path(os.getenv("OVC_DATA_DIR", HERE.parent / "code" / "data")) / "actionable-articles-preprocessed"
ARTS = sorted(MD_DIR.glob("*.md"))


def vocab(omics=("mRNA", "CNA", "MUT")):
    """Gene symbols present in all given omics tables (plus T0), minus ambiguous symbols."""
    g = set.intersection(*[set(pd.read_csv(DATA / OMIC_FILES[o][0], nrows=0).columns) for o in omics]) | set(T0)
    return frozenset(x for x in g if len(x) >= 3 and x.isupper() and x not in AMBIGUOUS_SYMBOLS)


@lru_cache(None)
def texts():
    if not ARTS:
        raise FileNotFoundError(f"No Markdown articles in {MD_DIR}; run code/00_pdf_preprocessor.py or set OVC_DATA_DIR")
    return tuple(open(a, encoding="utf-8", errors="ignore").read() for a in ARTS)


@lru_cache(None)
def pairs(unit, prog_only, genes):
    return co_mentions(texts(), genes, unit, PROG if prog_only else None)


def build(genes, unit="sentence", min_art=2, prog_only=False, seeds=T0, rank="strength", n=10, depth=3):
    return tiers_from_pairs(pairs(unit, prog_only, genes), seeds, min_art, rank, n, depth)[0]


def prognostic_seeds(genes, unit="sentence", n=10):
    """Literature-only seeds: genes named in survival/prognosis text in the most articles."""
    return top_mentioned(texts(), genes, n, unit, PROG)


if __name__ == "__main__":
    tiers = build(vocab())
    for k, g in tiers.items():
        print(k, g)
    # The committed data/literature_tiers.json is an older run (hash-order tie-break); --save overwrites it.
    if "--save" in sys.argv:
        json.dump(tiers, open(DATA / "literature_tiers.json", "w"), indent=1)
