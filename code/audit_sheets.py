#!/usr/bin/env python3
"""Blinded sheets for the human audit of the extracted effects (research log, round 32).

    python audit_sheets.py --out ../results/audit
    python audit_sheets.py --out DIR --shrink DIR/key.csv   # smaller audit: 50 edges, 25 + 25 rejected (round 33, amendment)

100 random directed edges (one random source sentence each) and 200 rejected units: 100 that the model read without an
effect and 100 without a verb cue, never read. The reviewer file does not say which model answer or group a row has;
key.csv holds that and the sampling fraction. Seed 0.
"""
import argparse
import random
from pathlib import Path

import pandas as pd

from build_causal_gene_network import candidate_units

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--shrink", type=Path, help="existing key.csv: keep 50 edges and 25 of each rejected group (seed 0)")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
R = random.Random(0)


def write(k):
    k.to_csv(a.out / "key.csv", index=False)
    b = k[["item", "pmid", "genes", "sentence"]].assign(**{"effect stated? (yes/no/unclear)": "", "source gene": "", "target gene": "",
        "sign (activates/inhibits/not stated)": "", "evidence (experiment/cited/hypothesis)": "", "note": ""})
    for who in ("reviewer_1", "reviewer_2"):
        b.to_csv(a.out / f"audit_{who}.csv", index=False)
    print(k.group.value_counts().to_dict())


if a.shrink:
    old = pd.read_csv(a.shrink)
    keep = {"edge": 50, "read, no effect": 25, "no cue, not read": 25}
    k = pd.concat([g.sample(keep[n], random_state=0).assign(fraction=g.fraction * keep[n] / len(g)) for n, g in old.groupby("group")])
    k = k.sample(frac=1, random_state=0).drop(columns="item")
    k.insert(0, "item", range(1, len(k) + 1))
    write(k)
    raise SystemExit
root = Path(__file__).resolve().parent
e = pd.read_csv(root / "../results/causal_pubmed/causal_edges.csv")
s = pd.read_csv(root / "../results/causal_pubmed/causal_sentences.csv", dtype=str)
links = {tuple(sorted((x.gene_a, x.gene_b))): int(x.articles) for x in pd.read_csv(root / "../survival/data/modules_pubmed/gene_modules_edges.csv").itertuples()}
texts = [(f.stem, f.read_text(encoding="utf-8", errors="ignore")) for f in sorted((root / "data/pubmed_md/actionable-articles-preprocessed").glob("*.md"))]
read = candidate_units(texts, links, False)
every = candidate_units(texts, links, True)
seen, hit = {(c[0], c[1]) for c in read}, set(zip(s.article, s.sentence))
silent = [c for c in read if (c[0], c[1]) not in hit]
uncued = [c for c in every if (c[0], c[1]) not in seen]
rows = []
for r in e.iloc[sorted(R.sample(range(len(e)), 100))].itertuples():
    q = s[(s.source == r.source) & (s.target == r.target)]
    x = q.iloc[R.randrange(len(q))]
    rows.append({"group": "edge", "fraction": 100 / len(e), "pmid": x.article, "genes": ", ".join(sorted((r.source, r.target))), "sentence": x.sentence,
                 "model": f"{r.source} {x.effect} {r.target} ({x.evidence}); edge sign {r.sign}"})
for name, pool in (("read, no effect", silent), ("no cue, not read", uncued)):
    for c in R.sample(pool, 100):
        rows.append({"group": name, "fraction": 100 / len(pool), "pmid": c[0], "genes": ", ".join(sorted(c[2])), "sentence": c[1], "model": "none"})
R.shuffle(rows)
k = pd.DataFrame(rows)
k.insert(0, "item", range(1, len(k) + 1))
write(k)
print("edges", len(e), "read without effect", len(silent), "no cue", len(uncued), "read", len(read))
