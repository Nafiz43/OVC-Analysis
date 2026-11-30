"""Build equal-size literature tiers from the 1,004 preprocessed articles.

Graph: genes are nodes; an edge joins two genes when they are named in the same
text unit (sentence or paragraph) in at least MIN_ART articles. Optionally only
units that talk about survival/prognosis count. Tier 0 = seed genes. Tier k =
genes at graph distance k from the seeds, ranked by how many articles link them
to tier k-1 (or drawn at random); N genes per tier are kept.
Run:  python build_tiers.py          (prints the default variant; --save writes data/literature_tiers.json)
"""
import itertools, json, os, random, re, sys
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import pandas as pd
from survival_cv import DATA, HERE, OMIC_FILES

T0 = ["TP53", "BRCA1", "BRCA2", "PIK3CA", "KRAS", "ARID1A", "CCNE1", "MYC", "NF1", "RB1"]
# Symbols that are also common acronyms or words in these papers.
STOP = {"HGS", "CAT", "SET", "MAX", "REST", "CAST", "IMPACT", "SHE", "WAS", "PIGS", "CEL", "GAN",
        "CAN", "ACE", "TAT", "SCD", "ARC", "ATP", "COX", "MRI", "PET", "CT", "AIM", "CAP", "MAL",
        "STAR", "TEC", "SRI", "ROC", "CLOCK", "MARS", "SPR", "PAH", "CRP", "BMI", "HR", "DAP",
        "NHS", "FAS", "PDF", "TIME", "MET1", "IDS", "ICE", "SDS", "VIP", "SI", "GC", "CS", "MS"}
PROG = re.compile(r"surviv|prognos|hazard ratio|mortality|recurrence|relapse|outcome", re.I)
TOK = re.compile(r"\b[A-Z][A-Z0-9-]{2,}\b")
SPLIT = {"sentence": r"(?<=[.;!?])\s+|\n+", "paragraph": r"\n\s*\n"}
# Markdown articles from code/00_pdf_preprocessor.py (OVC_DATA_DIR overrides code/data, as in code/ovc_common.py)
MD_DIR = Path(os.getenv("OVC_DATA_DIR", HERE.parent / "code" / "data")) / "actionable-articles-preprocessed"
ARTS = sorted(MD_DIR.glob("*.md"))


def vocab(omics=("mRNA", "CNA", "MUT")):
    """Gene symbols present in all given omics tables (plus T0), minus STOP words."""
    g = set.intersection(*[set(pd.read_csv(DATA / OMIC_FILES[o][0], nrows=0).columns) for o in omics]) | set(T0)
    return frozenset(x for x in g if len(x) >= 3 and x.isupper() and x not in STOP)


@lru_cache(None)
def units(unit, genes):
    """Per article: list of (gene set, mentions survival?) for each text unit."""
    if not ARTS:
        raise FileNotFoundError(f"No Markdown articles in {MD_DIR}; run code/00_pdf_preprocessor.py or set OVC_DATA_DIR")
    out = []
    for a in ARTS:
        txt = open(a, encoding="utf-8", errors="ignore").read()
        out.append([(frozenset(TOK.findall(u)) & genes, bool(PROG.search(u))) for u in re.split(SPLIT[unit], txt)])
    return out


def build(genes, unit="sentence", min_art=2, prog_only=False, seeds=T0, rank="strength", n=10, depth=3):
    pair_arts = defaultdict(set)
    for i, art in enumerate(units(unit, genes)):
        for hit, p in art:
            if p or not prog_only:
                for pr in itertools.combinations(sorted(hit), 2):
                    pair_arts[pr].add(i)
    adj = defaultdict(Counter)
    for (u, v), s in pair_arts.items():
        if len(s) >= min_art:
            adj[u][v] = adj[v][u] = len(s)
    tiers, placed, frontier = {"T0": list(seeds)}, set(seeds), set(seeds)
    for k in range(1, depth + 1):
        ring = {v for u in frontier for v in adj[u]} - placed
        if len(ring) < n:
            break
        if rank == "strength":
            score = {v: sum(adj[v][u] for u in frontier) for v in ring}
            tiers[f"T{k}"] = sorted(ring, key=lambda v: (-score[v], v))[:n]   # ties broken by name
        else:
            tiers[f"T{k}"] = random.Random(k).sample(sorted(ring), n)
        placed |= ring
        frontier = ring
    return tiers


def prognostic_seeds(genes, unit="sentence", n=10):
    """Literature-only seeds: genes named in survival/prognosis text in the most articles."""
    c = Counter()
    for art in units(unit, genes):
        c.update(set().union(*[h for h, p in art if p] or [set()]))
    return sorted(c, key=lambda g: (-c[g], g))[:n]


if __name__ == "__main__":
    tiers = build(vocab())
    for k, g in tiers.items():
        print(k, g)
    # The committed data/literature_tiers.json is an older run (hash-order tie-break); --save overwrites it.
    if "--save" in sys.argv:
        json.dump(tiers, open(DATA / "literature_tiers.json", "w"), indent=1)
