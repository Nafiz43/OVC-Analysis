"""Build equal-size literature tiers from the 1,005 preprocessed articles.

Graph: genes are nodes; an edge joins two genes when they are named in the same
sentence in at least MIN_ART articles. Tier 0 = the original 10 seed genes.
Tier k = genes at graph distance k from the seeds, ranked by how many articles
link them to tier k-1; the top N of each tier are kept.
Run from RQ1-Analysis/:  .venv/bin/python build_tiers.py
"""
import glob, itertools, json, re
from collections import Counter, defaultdict
import pandas as pd

N, MIN_ART = 10, 2
T0 = ["TP53", "BRCA1", "BRCA2", "PIK3CA", "KRAS", "ARID1A", "CCNE1", "MYC", "NF1", "RB1"]
# Symbols that are also common acronyms or words in these papers.
STOP = {"HGS", "CAT", "SET", "MAX", "REST", "CAST", "IMPACT", "SHE", "WAS", "PIGS", "CEL", "GAN",
        "CAN", "ACE", "TAT", "SCD", "ARC", "ATP", "COX", "MRI", "PET", "CT", "AIM", "CAP", "MAL",
        "STAR", "TEC", "SRI", "ROC", "CLOCK", "MARS", "SPR", "PAH", "CRP", "BMI", "HR", "DAP",
        "NHS", "FAS", "PDF", "TIME", "MET1", "ICE", "SDS", "VIP", "SI", "GC", "CS", "MS"}

cols = lambda f: set(pd.read_csv(f, nrows=0).columns)
genes = (cols("data/mrna_ov_tcga.csv") & cols("data/cna_ov_tcga (1).csv")
         & cols("data/final_df_ov_tcga_mutations.csv")) | set(T0)
genes = {g for g in genes if len(g) >= 3 and g.isupper() and g not in STOP}
tok = re.compile(r"\b[A-Z][A-Z0-9-]{2,}\b")

pair_arts, gene_arts = defaultdict(set), Counter()
arts = sorted(glob.glob("../code/data/actionable-articles-preprocessed/*.md"))
for a in arts:
    seen = set()
    for sent in re.split(r"(?<=[.;!?])\s+|\n+", open(a, encoding="utf-8", errors="ignore").read()):
        hit = sorted(set(tok.findall(sent)) & genes)
        seen.update(hit)
        for p in itertools.combinations(hit, 2):
            pair_arts[p].add(a)
    gene_arts.update(seen)

adj = defaultdict(Counter)
for (u, v), s in pair_arts.items():
    if len(s) >= MIN_ART:
        adj[u][v] = adj[v][u] = len(s)

tiers, placed, frontier = {"T0": T0}, set(T0), set(T0)
for k in (1, 2, 3):
    ring = {v for u in frontier for v in adj[u]} - placed       # all genes at distance k
    score = Counter({v: sum(adj[v][u] for u in frontier) for v in ring})
    tiers[f"T{k}"] = [g for g, _ in score.most_common(N)]
    placed |= ring
    frontier = ring
    print(f"T{k}: {len(ring)} genes at distance {k}; kept {tiers[f'T{k}']}")

print(f"articles {len(arts)}; T0 article counts:", {g: gene_arts[g] for g in T0})
for k, g in tiers.items():
    print(k, "article mentions:", [gene_arts[x] for x in g])
json.dump(tiers, open("data/literature_tiers.json", "w"), indent=1)
