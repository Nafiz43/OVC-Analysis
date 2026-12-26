#!/usr/bin/env python3
"""H35: among pairs already linked at cutoff c with no stated effect yet, do shared neighbours help rank those that get one in (c, c+2]?

    python effect_forecast.py --pairs data/pubmed_corpus/pairs.jsonl --effects ../results/causal_pubmed/causal_sentences.csv --out ../results/effect_forecast

Protocol: research log, round 32. Trained at c-2, frozen, scored at c. Features come from articles <= c only.
"""
import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forward_test import ap_hits

G = {}


def first_years(effects, year, experiment):
    """{pair: sorted years of the articles that state an effect between the two genes, either direction}"""
    e = pd.read_csv(effects, dtype=str)
    if experiment:
        e = e[e.evidence == "experiment"]
    out = {}
    for a, s, t in zip(e.article, e.source, e.target):
        out.setdefault(tuple(sorted((s, t))), set()).add(year[a])
    return out


def window(R, c, stated, label):
    """Candidates: linked at c, no effect (of any evidence type) stated up to c. Positive: `label` effect in (c, c+2]."""
    gene, recent, prev, pair, last = Counter(), Counter(), Counter(), Counter(), {}
    for r in R:
        y = r["year"]
        if y > c:
            continue
        ps = [tuple(sorted(p)) for p in r["pairs"]]
        gene.update(r["genes"]); pair.update(ps)
        recent.update(r["genes"] if y > c - 2 else ())
        prev.update(r["genes"] if c - 4 < y <= c - 2 else ())
        for p in ps:
            last[p] = max(y, last.get(p, 0))
    linked = [p for p, n in pair.items() if n >= 2]
    nodes = sorted({g for p in linked for g in p})
    ix = {g: i for i, g in enumerate(nodes)}
    A = np.zeros((len(nodes),) * 2, np.float32)
    for a, b in linked:
        A[ix[a], ix[b]] = A[ix[b], ix[a]] = 1
    deg = A.sum(1)
    cand = sorted(p for p in linked if not any(y <= c for y in stated.get(p, ())))
    i, j = np.array([ix[a] for a, _ in cand]), np.array([ix[b] for _, b in cand])
    y = np.array([any(c < t <= c + 2 for t in label.get(p, ())) for p in cand], int)
    col = lambda f: np.array([f[g] for g in nodes], np.float32)
    f = []
    for v in (np.log1p(col(gene)), np.log1p(deg), np.log1p(col(recent)), np.log((col(recent) + 1) / (col(prev) + 1))):
        f += [np.minimum(v[i], v[j]), np.maximum(v[i], v[j])]
    f += [np.log1p([pair[p] for p in cand]), np.array([1 / (1 + c - last[p]) for p in cand])]
    nb = [np.log1p(M[i, j]) for M in (A @ A, (A / np.log(np.maximum(deg, 2))) @ A, (A / np.maximum(deg, 1)) @ A)]
    return {"nodes": nodes, "i": i, "j": j, "y": y, "pairs": cand, "attention": np.column_stack(f), "neighbours": np.column_stack(f + nb)}


def init(g):          # workers that are not forked start with an empty G
    G.update(g)


def boot(seed):
    rng = np.random.default_rng(seed)
    n = len(G["genes"])
    c = np.bincount(rng.integers(n, size=n), minlength=n).astype(float)
    d = []
    for W in G["windows"]:
        w = c[W["gi"]] * c[W["gj"]]
        if not (w * W["y"]).any():
            return np.nan
        a, b = (ap_hits(W["y"][o], w[o], s)[0] for o, s in zip(W["order"], W["sorted"]))
        d.append(b - a)
    return np.mean(d)


def run(R, cutoffs, stated, label, n_boot, workers, out, name):
    rows, W = [], []
    for c in cutoffs:
        tr, te = window(R, c - 2, stated, label), window(R, c, stated, label)
        row = {"window": f"{c + 1}-{c + 2}", "train_pairs": len(tr["y"]), "train_positives": int(tr["y"].sum()), "pairs": len(te["y"]), "positives": int(te["y"].sum())}
        tie = np.random.default_rng(0).permutation(len(te["y"]))
        te["order"], te["sorted"] = [], []
        for m in ("attention", "neighbours"):
            s = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(tr[m], tr["y"]).decision_function(te[m])
            o = tie[np.argsort(-s[tie], kind="stable")]
            te["order"].append(o)
            te["sorted"].append(s[o])
            row |= {f"ap_{m}": average_precision_score(te["y"], s), f"auc_{m}": roc_auc_score(te["y"], s), f"hits100_{m}": int(te["y"][o[:100]].sum())}
            pd.DataFrame([(*te["pairs"][k], te["y"][k]) for k in o[:100]], columns=["gene_a", "gene_b", "positive"]).to_csv(out / f"top100_{name}_{c}_{m}.csv", index=False)
        rows.append(row); W.append(te)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{name}.csv", index=False)
    print(f"\n{name}\n{df.round(4).to_string(index=False)}")
    G["genes"] = sorted({g for w in W for g in w["nodes"]})
    gid = {g: k for k, g in enumerate(G["genes"])}
    for w in W:
        ids = np.array([gid[g] for g in w["nodes"]])
        w["gi"], w["gj"] = ids[w["i"]], ids[w["j"]]
    G["windows"] = W
    with Pool(workers, init, (G,)) as p:
        b = np.array(p.map(boot, range(n_boot), chunksize=20))
    skipped, b = int(np.isnan(b).sum()), b[~np.isnan(b)]
    gain, (lo, hi) = (df.ap_neighbours - df.ap_attention).mean(), np.percentile(b, [2.5, 97.5])
    p = ((b <= 0).sum() + 1) / (len(b) + 1)
    res = {"gain_mean_ap": gain, "ci": [lo, hi], "p_one_sided": p, "resamples": len(b), "skipped": skipped, "pass": bool(p < 0.05 and lo > 0)}
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--effects", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R = [r for r in map(json.loads, a.pairs.open()) if r["year"] <= 2024]
    year = {str(r["pmid"]): r["year"] for r in R}
    stated = first_years(a.effects, year, False)
    for name, lab in (("any_statement", stated), ("experiment_only", first_years(a.effects, year, True))):
        run(R, (2018, 2020, 2022), stated, lab, a.bootstrap, a.workers, a.out, name)


if __name__ == "__main__":
    main()
