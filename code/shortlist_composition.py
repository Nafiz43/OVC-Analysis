#!/usr/bin/env python3
"""The frozen top 100 lists after adjustment for immune and stromal scores (research log, round 34).

    python shortlist_composition.py --estimate DIR --rsem tcga_rsem_long.csv --published published_scores.txt

Scores follow the ESTIMATE R package 1.0.13 (single-sample enrichment of its 141 stromal and 141 immune genes among 10,412 common genes).
DIR is its inst/extdata folder. The primary scores leave out every gene of the cohort's frozen lists, from the signatures and from the
ranking, so no tested gene adjusts itself. --rsem: sample, Entrez id, RSEM value of TCGA-OV (cBioPortal, ov_tcga_rna_seq_v2_mrna).
"""
import argparse
import io
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import shortlist_support as S

SHOW = [("CD8A", "CXCL13"), ("CENPA", "MELK")]


def scores(X, sets):
    """samples x sets ESTIMATE scores of a genes x samples table."""
    m, n = 1e4 * rankdata(X.to_numpy(float), axis=0) / len(X), len(X)
    out = {}
    for name, genes in sets.items():
        tag, v = X.index.isin(genes), []
        for c in m.T:
            o = np.argsort(-c, kind="stable")
            t, w = tag[o], c[o] ** 0.25 * tag[o]
            v.append((np.cumsum(w) / w.sum() - np.cumsum(~t) / (n - tag.sum())).sum())
        out[name] = v
    return pd.DataFrame(out, index=X.columns)


def raw(cohort, common, rsem):
    """genes (Entrez id) x tumours, expression that is not scaled per gene."""
    if cohort == "tcga":
        t = pd.read_csv(rsem, names=["s", "g", "v"], dtype={"g": str})
        t = t[t.s.str.endswith("-01")]
        return t.assign(p=t.s.str[:12]).pivot_table(index="g", columns="p", values="v").dropna()
    import gzip
    txt = gzip.open(S.REF / "GSE9891_series_matrix.txt.gz", "rt").read()
    X = pd.read_csv(io.StringIO(txt.split("!series_matrix_table_begin\n")[1].split("!series_matrix_table_end")[0]), sep="\t", index_col=0)
    probe = S.platform()[0]
    X = X[X.index.isin(probe)]
    keep = X.columns.isin(S.expression(cohort).index)
    X = X.loc[:, keep]
    X = X.assign(g=[probe[p] for p in X.index], m=X.mean(axis=1)).sort_values("m").drop_duplicates("g", keep="last")
    return X.drop(columns="m").set_index("g")


def resid(X, V, w):
    q = np.sqrt(w)[:, None]
    return X - V @ np.linalg.lstsq(V * q, X * q, rcond=None)[0]


def boot(a):
    X, V, i, j, n, t, seed = a
    w = np.bincount(np.random.default_rng(seed).integers(len(X), size=len(X)), minlength=len(X)).astype(float)
    r = S.absr(X if V is None else resid(X, V, w), i, j, w)
    return r[n].mean() - r[t].mean()


def main(a):
    com = pd.read_csv(a.estimate / "common_genes.txt", sep="\t", dtype=str)
    sym = dict(zip(com.GeneSymbol, com.EntrezID))
    sig = {l.split("\t")[0].replace("Signature", "").lower(): l.rstrip("\n").split("\t")[2:] for l in open(a.estimate / "SI_geneset.gmt")}
    sig = {k: {g for g in v if g} for k, v in sig.items()}
    # check 1: the package's own example must give the package's own scores
    ex = pd.read_csv(a.estimate / "sample_input.gct", sep="\t", skiprows=2, index_col=0).iloc[:, 1:]
    ref = pd.read_csv(a.estimate / "sample_estimate.gct", sep="\t", skiprows=2, index_col=0).iloc[:, 1:]
    ex = ex[ex.index.isin(com.GeneSymbol)].sort_index()
    ours = scores(ex, sig)
    res = {"check_package_example_max_abs_difference": float(np.abs(ours.to_numpy().T - ref.iloc[:2].to_numpy(float)).max()),
           "check_package_example_correlation": [float(np.corrcoef(ours.iloc[:, k], ref.iloc[k].astype(float))[0, 1]) for k in range(2)]}
    e = S.entrez()
    ids = {k: {sym[g] for g in v if g in sym} for k, v in sig.items()}
    res["signature_genes"] = {k: len(v) for k, v in ids.items()}
    for cohort in ("gse9891", "tcga"):
        df = pd.read_csv(S.OUT / f"frozen_{cohort}.csv")
        genes = sorted(set(df.gene_a) | set(df.gene_b))
        E = S.expression(cohort)[genes]
        R = raw(cohort, com, a.rsem)
        R = R[R.index.isin(com.EntrezID)]
        full = scores(R, ids)
        tested = {e[g] for g in genes if g in e}
        cut = R[~R.index.isin(tested)]
        use = scores(cut, ids)
        p = E.index.intersection(full.index)
        E, full, use = E.loc[p], full.loc[p], use.loc[p]
        o = {"tumours": len(p), "common_genes": len(R), "tested_genes_removed": len(R) - len(cut),
             "signature_genes_left": {k: [int(cut.index.isin(v).sum()), int(R.index.isin(v).sum())] for k, v in ids.items()},
             "score_vs_full_correlation": {k: float(np.corrcoef(use[k], full[k])[0, 1]) for k in ids},
             "immune_stromal_correlation": float(np.corrcoef(use.immune, use.stromal)[0, 1])}
        if cohort == "tcga":
            pub = pd.read_csv(a.published, sep="\t").assign(p=lambda d: d.ID.str[:12]).drop_duplicates("p").set_index("p").reindex(p)
            o["check_published_scores_correlation"] = {k: float(pub[f"{k.title()}_score"].corr(full[k])) for k in ids} | {"tumours": int(pub.ID.notna().sum())}
        X = E.to_numpy(float)
        ix = {g: n for n, g in enumerate(E)}
        i, j = df.gene_a.map(ix).to_numpy(), df.gene_b.map(ix).to_numpy()
        n, t = (df.list == "neighbours").to_numpy(), (df.list == "attention").to_numpy()
        z = lambda d: np.c_[np.ones(len(d)), (d - d.mean()) / d.std()]
        cov = {"unadjusted": None, "immune and stromal": use, "immune only": use[["immune"]], "stromal only": use[["stromal"]], "full signatures": full}
        if cohort == "tcga":
            pu = pd.read_csv(S.REF / "tcga_absolute_purity.txt", sep="\t")
            pu = pu.assign(p=pu["array"].str[:12]).drop_duplicates("p").set_index("p")["purity"].reindex(p)
            cov |= {"unadjusted, purity known": pu.to_frame(), "purity": pu.to_frame(), "purity, immune and stromal": use.assign(purity=pu)}
        ab = [int(np.flatnonzero((df.gene_a.isin(q) & df.gene_b.isin(q)).to_numpy())[0]) if (df.gene_a.isin(q) & df.gene_b.isin(q)).any() else None for q in SHOW]
        for name, c in cov.items():
            ok = np.ones(len(p), bool) if c is None else c.notna().all(axis=1).to_numpy()
            V = None if name.startswith("unadjusted") else z(c[ok])
            Y = X[ok]
            r = S.absr(Y if V is None else resid(Y, V, np.ones(len(Y))), i, j)
            with Pool(12) as pool:
                B = np.array(pool.map(boot, [(Y, V, i, j, n, t, s) for s in range(a.boot)], chunksize=20))
            M = pd.Series(r[df.list == "matched"]).groupby(df.match_of[df.list == "matched"].to_numpy()).mean()
            P = df[(df.list == "neighbours") & df["rank"].isin(M.index)]
            d, names = r[P.index] - M.loc[P["rank"]].to_numpy(), sorted(set(P.gene_a) | set(P.gene_b))
            gi, rng, Q = {g: k for k, g in enumerate(names)}, np.random.default_rng(0), []
            for _ in range(a.boot):          # genes of the pick resampled, as in round 31
                q = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
                w = q[P.gene_a.map(gi)] * q[P.gene_b.map(gi)]
                if w.sum():
                    Q.append((w * d).sum() / w.sum())
            o[name] = {"tumours": int(ok.sum()), "neighbours": r[n].mean(), "attention": r[t].mean(), "difference": r[n].mean() - r[t].mean(),
                       "ci": np.percentile(B, [2.5, 97.5]).tolist(), "p_one_sided": ((B <= 0).sum() + 1) / (len(B) + 1),
                       "matched": {"pick": r[P.index].mean(), "control": M.loc[P["rank"]].mean(), "difference": d.mean(), "ci": np.percentile(Q, [2.5, 97.5]).tolist()},
                       "pairs": {"-".join(q): None if k is None else float(r[k]) for q, k in zip(SHOW, ab)}}
        res[cohort] = o
    ps = sorted((res[c]["immune and stromal"]["p_one_sided"], c) for c in ("gse9891", "tcga"))
    res["holm"] = {ps[0][1]: min(1, 2 * ps[0][0]), ps[1][1]: max(min(1, 2 * ps[0][0]), ps[1][0])}
    (S.OUT / "composition.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimate", type=Path, required=True)
    ap.add_argument("--rsem", type=Path, required=True)
    ap.add_argument("--published", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    main(ap.parse_args())
