#!/usr/bin/env python3
"""Round 27: SemMedDB as an outside outcome and baseline (H25, H26, H26b; rule in research_log.md).

    python semmeddb_baseline.py --genes genes.csv --semmed-dir /path/to/semmeddb --splits 2016-2022

Inputs from semmeddb_extract.py (citations_year.tsv.gz, predication_genes.tsv.gz) plus NCBI
Homo_sapiens.gene_info.gz in --semmed-dir. Gene arguments: gngm, or aapp with an Entrez Gene ID; Entrez
IDs map to human symbols, a gngm argument with no Entrez ID maps by an exact name match; only symbols
in --genes are kept; an argument that maps to more than one symbol is dropped (logged in round 27).
For each cutoff x (SemMedDB citations up to x; labels from x+1 to --end):
  H1 type: pairs of genes of our co-mention network up to x, unlinked there, with no SemMedDB citation
           up to x; new = 2+ later citations, exactly 1 left out.
  H2 type: our full-corpus co-mention links (both genes in the network up to x) with no SemMedDB
           effect (INHIBITS, STIMULATES, CAUSES, AUGMENTS, DISRUPTS) up to x; new = 1+ later effect.
Features (log1p, class-balanced logistic regression, 5-fold out of fold):
  P = PubMed-wide popularity (SemMedDB citations naming each gene), S = SemMedDB structure (degree of
  each gene, common neighbours, Adamic-Adar, resource allocation; link = 2+ citations), O = the same
  five in our co-mention network, C = the pair's co-mention count in our corpus up to x.
  H25 = P+O vs P (H1 type); H26 = P+S+O vs P+S (H1 type); H26b = P+S+C+O vs P+S+C (H2 type).
Gene bootstrap of the mean gain over cutoffs (as H18), Holm x3. Writes semmeddb_round27.csv / _tests.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from react_gpt.text import GENE_SYMBOL_RE, co_mentions
from sklearn.metrics import roc_auc_score

from build_gene_tiers import read_genes
from causal_vs_comention_links import oof_pred, structure
from ovc_common import MD_DIR
from temporal_link_validation import article_year

ROOT = Path(__file__).resolve().parent.parent
EFFECTS = {"INHIBITS", "STIMULATES", "CAUSES", "AUGMENTS", "DISRUPTS"}


def load_semmed(d, vocab):
    info = pd.read_csv(d / "Homo_sapiens.gene_info.gz", sep="\t", usecols=["#tax_id", "GeneID", "Symbol"])
    sym = dict(zip(info.loc[info["#tax_id"] == 9606, "GeneID"].astype(str), info.Symbol))

    def gene(cui, name, stype):
        ids = [p for p in cui.split("|") if p.isdigit()]
        if ids:
            g = {sym[i] for i in ids if i in sym}
        elif stype == "gngm":
            g = {name}
        else:
            g = set()
        g &= vocab
        return next(iter(g)) if len(g) == 1 else None

    cols = ["pmid", "pred", "sc", "sn", "st", "oc", "on", "ot"]
    df = pd.read_csv(d / "predication_genes.tsv.gz", sep="\t", names=cols, dtype=str, quoting=3, keep_default_na=False)
    print(f"SemMedDB rows with a gngm or aapp argument: {len(df):,}", flush=True)
    for s in "so":
        key = df[[f"{s}c", f"{s}n", f"{s}t"]].drop_duplicates()
        key[f"{s}g"] = [gene(*r) if r[2] != "-" else None for r in key.itertuples(index=False)]
        df = df.merge(key, on=[f"{s}c", f"{s}n", f"{s}t"], how="left")
    cit = pd.read_csv(d / "citations_year.tsv.gz", sep="\t", names=["pmid", "year"], dtype={"pmid": str})
    df = df.merge(cit, on="pmid", how="inner")
    df = df[["pmid", "year", "pred", "sg", "og"]]
    men = pd.concat([df[["pmid", "year", "sg"]].set_axis(["pmid", "year", "gene"], axis=1),
                     df[["pmid", "year", "og"]].set_axis(["pmid", "year", "gene"], axis=1)]).dropna().drop_duplicates()
    pr = df.dropna(subset=["sg", "og"])
    pr = pr[pr.sg != pr.og]
    swap = pr.sg > pr.og
    a, b = pr.sg.where(~swap, pr.og), pr.og.where(~swap, pr.sg)
    pr = pd.DataFrame({"a": a.values, "b": b.values, "pmid": pr.pmid.values, "year": pr.year.values,
                       "effect": pr.pred.isin(EFFECTS).values})
    pr = pr.groupby(["a", "b", "pmid", "year"], as_index=False).effect.max()
    print(f"mapped: {men.gene.nunique():,} genes in {men.pmid.nunique():,} citations; "
          f"{len(pr):,} gene-pair citations ({pr.effect.sum():,} with an effect), "
          f"{len(pr[['a', 'b']].drop_duplicates()):,} pairs", flush=True)
    return men, pr


def semmed_structure(pr_old, genes_all, gix, nodes):
    """Degree, CN, AA, RA of the SemMedDB gene graph (link = 2+ citations), for the given nodes."""
    c = pr_old.groupby(["a", "b"]).size()
    c = c[c >= 2].reset_index()
    i, j = c.a.map(gix).values, c.b.map(gix).values
    n = len(genes_all)
    A = sp.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    sub = A[[gix[g] for g in nodes]]
    cn = (sub @ sub.T).toarray()
    aa = (sub @ sp.diags(1 / np.log(np.maximum(deg, 2))) @ sub.T).toarray()
    ra = (sub @ sp.diags(1 / np.maximum(deg, 1)) @ sub.T).toarray()
    return deg[[gix[g] for g in nodes]], cn, aa, ra


def gain_test(runs, n_boot):
    """Mean over cutoffs of AUC(model) - AUC(baseline), gene bootstrap as H18 (vectorised volume_test)."""
    used = np.unique(np.concatenate([np.r_[i, j] for i, j, *_ in runs]))   # resample the genes of the runs only
    runs = [(np.searchsorted(used, i), np.searchsorted(used, j), *rest) for i, j, *rest in runs]
    n = len(used)

    def gain(c=None):
        d = []
        for i, j, y, pb, pm in runs:
            w = None if c is None else c[i] * c[j]
            if w is not None and len(set(y[w > 0])) < 2:
                continue
            d.append(roc_auc_score(y, pm, sample_weight=w) - roc_auc_score(y, pb, sample_weight=w))
        return np.mean(d)
    rng = np.random.default_rng(0)
    boot = np.array([gain(np.bincount(rng.integers(n, size=n), minlength=n).astype(float)) for _ in range(n_boot)])
    per = [roc_auc_score(y, pm) - roc_auc_score(y, pb) for _, _, y, pb, pm in runs]
    return gain(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), ((boot <= 0).sum() + 1) / (n_boot + 1), per


def holm(p):
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0
    for k, idx in enumerate(o):
        run = max(run, min(1, (len(p) - k) * p[idx]))
        adj[idx] = run
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, required=True)
    ap.add_argument("--semmed-dir", type=Path, required=True)
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--edges", type=Path, default=ROOT / "results/expression_and_subtype/modules_corpus4011/gene_modules_edges.csv")
    ap.add_argument("--splits", default="2016-2022")
    ap.add_argument("--end", type=int, default=2024)
    ap.add_argument("--min-articles", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=ROOT / "results/semmeddb/round27")
    a = ap.parse_args()

    genes = read_genes(a.genes)
    texts, years = [], []
    for f in sorted(a.md_dir.glob("*.md")):
        t = f.read_text(encoding="utf-8", errors="ignore")
        if y := article_year(t):
            texts.append(t); years.append(y)
    years = np.array(years)
    pairs = co_mentions(texts, genes, "sentence")
    mentions = [set(GENE_SYMBOL_RE.findall(t)) & genes for t in texts]
    full_links = {tuple(sorted(p)) for p in zip(*pd.read_csv(a.edges)[["gene_a", "gene_b"]].T.values)}
    print(f"{len(texts)} articles with a year; {len(full_links)} full-corpus links", flush=True)

    men, pr = load_semmed(a.semmed_dir, genes)
    men, pr = men[men.year <= a.end], pr[pr.year <= a.end]
    genes_all = sorted(genes)
    gix = {g: k for k, g in enumerate(genes_all)}

    rows, runs = [], {"H25": [], "H26": [], "H26b": []}
    lo, hi = map(int, a.splits.split("-"))
    for x in range(lo, hi + 1):
        old = years <= x
        n_old = {p: int(old[np.fromiter(v, int)].sum()) for p, v in pairs.items()}
        co_old = {p for p, c in n_old.items() if c >= a.min_articles}
        nodes = sorted({g for p in co_old for g in p})
        ix = {g: i for i, g in enumerate(nodes)}
        art = dict.fromkeys(nodes, 0)
        for m, o in zip(mentions, old):
            if o:
                for g in m & ix.keys():
                    art[g] += 1
        pop_ours = np.array([art[g] for g in nodes], float)
        A, deg, cn, aa, ra = structure(co_old, nodes, ix)

        m_old = men[men.year <= x].groupby("gene").pmid.nunique()
        pop_pm = np.array([m_old.get(g, 0) for g in nodes], float)
        pr_old, pr_new = pr[pr.year <= x], pr[pr.year > x]
        sdeg, scn, saa, sra = semmed_structure(pr_old, genes_all, gix, nodes)
        cnt = lambda t: t.groupby(["a", "b"]).pmid.nunique().to_dict()
        old_any, new_any = cnt(pr_old), cnt(pr_new)
        old_eff, new_eff = cnt(pr_old[pr_old.effect]), cnt(pr_new[pr_new.effect])

        iu, ju = np.triu_indices(len(nodes), 1)
        key = [(nodes[i], nodes[j]) for i, j in zip(iu, ju)]
        later_any = np.array([new_any.get(k, 0) for k in key])
        A_co = A[iu, ju] > 0
        no_old_any = np.array([k not in old_any for k in key])
        no_old_eff = np.array([k not in old_eff for k in key])
        on_link = np.array([k in full_links for k in key])
        nold = np.array([n_old.get(k, 0) for k in key], float)
        targets = {"H1": ((~A_co) & no_old_any & (later_any != 1), later_any >= 2),
                   "H2": (on_link & no_old_eff, np.array([new_eff.get(k, 0) >= 1 for k in key]))}
        for tname, (cand, lab) in targets.items():
            i, j, y = iu[cand], ju[cand], lab[cand].astype(int)
            P = [pop_pm[i], pop_pm[j]]
            S = [sdeg[i], sdeg[j], scn[i, j], saa[i, j], sra[i, j]]
            O = [deg[i], deg[j], cn[i, j], aa[i, j], ra[i, j]]
            C = [nold[cand]]
            models = {"P": P, "P+S": P + S, "P+O": P + O, "P+S+O": P + S + O, "ours_pop+O": [pop_ours[i], pop_ours[j]] + O}
            if tname == "H2":
                models.update({"P+S+C": P + S + C, "P+S+C+O": P + S + C + O})
            pred = {k: oof_pred(v, y) for k, v in models.items()}
            r = {"cutoff": x, "type": tname, "network_genes": len(nodes), "candidates": int(cand.sum()), "new": int(y.sum())}
            r.update({f"auc_{k}": roc_auc_score(y, v) for k, v in pred.items()})
            rows.append(r)
            gi = np.array([gix[nodes[k]] for k in i]); gj = np.array([gix[nodes[k]] for k in j])
            if tname == "H1":
                runs["H25"].append((gi, gj, y, pred["P"], pred["P+O"]))
                runs["H26"].append((gi, gj, y, pred["P+S"], pred["P+S+O"]))
            else:
                runs["H26b"].append((gi, gj, y, pred["P+S+C"], pred["P+S+C+O"]))
            print(" | ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)

    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "semmeddb_round27.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    print(df.groupby("type").mean(numeric_only=True).round(3).T.to_string())

    tests = []
    for h, rs in runs.items():
        d, lo_, hi_, p, per = gain_test(rs, a.boot)
        tests.append({"hypothesis": h, "mean_gain": d, "ci_lo": lo_, "ci_hi": hi_, "p": p,
                      "positive_cutoffs": int(sum(g > 0 for g in per)), "cutoffs": len(per),
                      "per_cutoff_gain": " ".join(f"{g:+.4f}" for g in per)})
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t.p.values)
    t["pass"] = (t.mean_gain > 0) & (t.p_holm < 0.05) & (t.positive_cutoffs >= 5)
    t.to_csv(a.out / "semmeddb_round27_tests.csv", index=False)
    print(t.round(4).to_string(index=False))
    print("->", a.out)


if __name__ == "__main__":
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    main()
