#!/usr/bin/env python3
"""Biological support of the pairs that the forward models rank first (research log, rounds 30 and 31).

    python shortlist_support.py string                     # STRING evidence on the 2022 candidates (H29)
    python shortlist_support.py freeze --cohort gse9891    # rank, restrict to measurable pairs, write the frozen lists
    python shortlist_support.py open   --cohort gse9891    # only then read the expression values

freeze leaves out every article that uses the cohort, trains at cutoff 2020 and ranks at 2022. It reads gene names of the
cohort, never expression values. Run it, commit the lists, then run open.
"""
import argparse
import csv
import gzip
import io
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forward_test import last_of_ties, window

HERE = Path(__file__).resolve().parent
D, REF, SURV = HERE / "data", HERE / "data" / "ref", HERE.parent / "survival" / "data"
OUT = HERE.parent / "results" / "shortlist_support"
MODELS, N_BOOT, G = ("attention", "neighbours"), 2000, {}


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))


def records(drop=None):
    use = {r["pmid"]: r for r in csv.DictReader((D / "pubmed_md" / "uses.csv").open())}
    R = [json.loads(l) for l in (D / "pubmed_corpus" / "pairs.jsonl").open()]
    return [r for r in R if r["year"] <= 2024 and not (drop and int(use[r["pmid"]][drop]))]


def string_scores(genes):
    """{frozenset pair: (experiments, databases)} and the genes STRING knows, v12.0, scores 0-1."""
    info = pd.read_csv(REF / "9606.protein.info.v12.0.txt.gz", sep="\t")
    name = {p: g for p, g in zip(info.iloc[:, 0], info.preferred_name) if g in genes}
    out = {}
    for t in pd.read_csv(REF / "9606.protein.links.detailed.v12.0.txt.gz", sep=" ", chunksize=2_000_000,
                         usecols=["protein1", "protein2", "experimental", "database"]):
        t = t[t.protein1.isin(name) & t.protein2.isin(name) & ((t.experimental > 0) | (t.database > 0))]
        for a, b, e, d in zip(t.protein1, t.protein2, t.experimental, t.database):
            out[frozenset((name[a], name[b]))] = (e / 1000, d / 1000)
    return out, set(name.values())


def auc_ap(y, w, s):
    """Weighted AUC and average precision, with tied scores as one step. y, w and s are sorted by falling score s."""
    tp, fp = np.cumsum(w * y), np.cumsum(w * (1 - y))
    cut = last_of_ties(s) & (tp + fp > 0)
    tp, fp = np.r_[0, tp[cut]], np.r_[0, fp[cut]]
    return ((np.diff(fp) * (tp[1:] + tp[:-1]) / 2).sum() / (tp[-1] * fp[-1]),
            (np.diff(tp) * tp[1:] / (tp + fp)[1:]).sum() / tp[-1])


def init(g):          # workers that are not forked start with an empty G
    G.update(g)


def boot_string(seed):
    n = G["n"]
    c = np.bincount(np.random.default_rng(seed).integers(n, size=n), minlength=n).astype(float)
    w = c[G["i"]] * c[G["j"]]
    a, b = (auc_ap(G["y"][o], w[o], s) for o, s in zip(G["order"], G["sorted"]))
    return b[0] - a[0], b[1] - a[1]


def string_test():
    W = window(records(), 2022)
    N = np.array(W["nodes"])
    known, have = string_scores(set(N))
    inS = np.isin(N, list(have))
    k = inS[W["i"]] & inS[W["j"]]
    i, j = W["i"][k], W["j"][k]
    ix = {g: n for n, g in enumerate(N)}
    L = np.zeros((len(N), len(N)), np.int8)
    for p, (e, d) in known.items():
        if len(p) == 2 and max(e, d) >= 0.4:
            a, b = (ix[g] for g in p)
            L[a, b] = L[b, a] = 1
    y = L[i, j].astype(int)
    res, order = {"pairs": len(y), "string_pairs": int(y.sum()), "genes": int(inS.sum())}, []
    ranked = []
    for m in MODELS:
        s = cross_val_predict(model(), W[m][k], y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function", n_jobs=5)
        res[m] = {"auc": roc_auc_score(y, s), "ap": average_precision_score(y, s)}
        order.append(np.argsort(-s, kind="stable"))
        ranked.append(s[order[-1]])
    G.update(n=len(N), i=i, j=j, y=y, order=order, sorted=ranked)
    with Pool(12, init, (G,)) as p:
        B = np.array(p.map(boot_string, range(N_BOOT), chunksize=10))
    for c, t in enumerate(("auc", "ap")):
        res[f"{t}_gain"] = {"gain": res["neighbours"][t] - res["attention"][t], "ci": np.percentile(B[:, c], [2.5, 97.5]).tolist(),
                            "p_one_sided": ((B[:, c] <= 0).sum() + 1) / (N_BOOT + 1)}
    (OUT / "string_2022.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- cohorts

def entrez():
    """symbol -> Entrez id (official symbol first, then a synonym that only one gene has)."""
    t = pd.read_csv(REF / "Homo_sapiens.gene_info.gz", sep="\t", usecols=["GeneID", "Symbol", "Synonyms"], dtype=str)
    syn = {}
    for g, s in zip(t.GeneID, t.Synonyms):
        for x in s.split("|"):
            syn.setdefault(x, set()).add(g)
    return {**{x: next(iter(g)) for x, g in syn.items() if len(g) == 1 and x != "-"}, **dict(zip(t.Symbol, t.GeneID))}


def platform():
    """probe -> Entrez id for probes that name one gene, and Entrez id -> (chromosome, start)."""
    txt = gzip.open(REF / "GPL570.annot.gz", "rt", errors="ignore").read()
    t = txt[txt.index("!platform_table_begin\n") + 22:txt.index("!platform_table_end")]
    t = pd.read_csv(io.StringIO(t), sep="\t", dtype=str, quoting=csv.QUOTE_NONE)
    t = t[t["Gene ID"].notna() & ~t["Gene ID"].fillna("").str.contains("///")]
    loc = {}
    for g, a in zip(t["Gene ID"], t["Chromosome annotation"].fillna("")):
        m = re.match(r"Chromosome (\w+), \S+ \((\d+)\.\.", a)
        if m:
            loc[g] = (m.group(1), int(m.group(2)))
    return dict(zip(t["ID"], t["Gene ID"])), loc


def measurable(cohort):
    if cohort == "tcga":
        return {c for c in pd.read_csv(SURV / "mrna_ov_tcga.csv", nrows=0).columns}
    have, e = set(platform()[0].values()), entrez()
    genes = {r["gene"] for r in csv.DictReader((D / "genes_r26.csv").open())}
    return {g for g in genes if e.get(g) in have}


def expression(cohort):
    """tumours x gene symbols."""
    if cohort == "tcga":
        m = pd.read_csv(SURV / "mrna_ov_tcga.csv").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
        return m.loc[:, ~m.columns.duplicated()].apply(pd.to_numeric, errors="coerce")
    txt = gzip.open(REF / "GSE9891_series_matrix.txt.gz", "rt").read()
    head, body = txt.split("!series_matrix_table_begin\n")
    keep = None
    for l in head.splitlines():
        if l.startswith("!Sample_characteristics"):
            v = np.array([x.strip('"') for x in l.split("\t")[1:]])
            for want in ("Type : Malignant", "Subtype : Ser/PapSer"):
                if v[0].split(" : ")[0] == want.split(" : ")[0]:
                    keep = (v == want) if keep is None else keep & (v == want)
        if l.startswith("!Sample_title"):
            titles = [x.strip('"') for x in l.split("\t")[1:]]
            assert len(set(titles)) == len(titles), "a patient appears twice"
    X = pd.read_csv(io.StringIO(body.split("!series_matrix_table_end")[0]), sep="\t", index_col=0).loc[:, keep]
    probe = platform()[0]
    X = X[X.index.isin(probe)]
    X = X.assign(g=[probe[p] for p in X.index], m=X.mean(axis=1)).sort_values("m").drop_duplicates("g", keep="last")  # highest mean probe
    X = X.drop(columns="m").set_index("g").T
    e = entrez()
    cols = {g: e[g] for g in measurable(cohort)}
    return pd.DataFrame({g: X[i] for g, i in cols.items() if i in X})


def freeze(cohort):
    R = records(cohort)
    tr, te = window(R, 2020), window(R, 2022)
    N, ok = np.array(te["nodes"]), measurable(cohort)
    okn = np.isin(N, list(ok))
    k = np.flatnonzero(okn[te["i"]] & okn[te["j"]])
    tie = np.random.default_rng(0).permutation(len(k))
    top, rank = {}, {}
    for m in MODELS:
        s = model().fit(tr[m], tr["y"]).decision_function(te[m][k])
        rank[m] = tie[np.argsort(-s[tie], kind="stable")]
        top[m] = rank[m][:100]
    print(f"{cohort}: {len(R)} articles, {len(N)} genes ({okn.sum()} measurable), {len(k):,} pairs; overlap of the two lists "
          f"{len(set(top['attention']) & set(top['neighbours']))}")
    F = te["attention"][k][:, :6]                  # log article count, degree, recent articles (smaller, larger gene)
    Z, hist = F / F.std(0), te["hist"][k]
    used, rows = set(top["attention"]) | set(top["neighbours"]), []
    def row(kind, r, x, match=""):
        p = k[x]
        return {"list": kind, "rank": r, "gene_a": N[te["i"][p]], "gene_b": N[te["j"][p]], "match_of": match, "prior_articles": int(te["hist"][p]),
                "later_articles": int(te["later"][p]), **{f"z{c}": round(float(Z[x, c]), 4) for c in range(6)}}
    for m in MODELS:
        rows += [row(m, r + 1, x) for r, x in enumerate(top[m])]
    for r, x in enumerate(top["neighbours"]):
        d = np.abs(Z - Z[x]).max(1)
        d[hist != hist[x]] = np.inf
        n = 0
        for c in np.argsort(d, kind="stable")[:400]:
            if n == 5 or d[c] > 0.25:
                break
            if c not in used:
                used.add(c)
                n += 1
                rows.append(row("matched", n, c, r + 1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"frozen_{cohort}.csv", index=False)
    t, c = df[df.list == "neighbours"], df[df.list == "matched"]
    t = t[t["rank"].isin(c.match_of)]
    print(f"matched: {len(c)} controls for {len(t)} of 100 picks; largest standardised difference "
          f"{max(abs(t[f'z{q}'].mean() - c.groupby('match_of')[f'z{q}'].mean().mean()) for q in range(6)):.3f}")
    for m in MODELS:
        print(m, " ".join(f"{a}-{b}" for a, b in df[df.list == m][["gene_a", "gene_b"]].head(15).itertuples(index=False)))


def absr(X, a, b, w=None):
    """|Pearson r| for index pairs of a tumours x genes array, with optional tumour weights."""
    w = np.ones(len(X)) if w is None else w
    Z = X - (w @ X) / w.sum()
    Z /= np.sqrt(w @ Z ** 2)
    return np.abs((Z[:, a] * Z[:, b] * w[:, None]).sum(0))


def open_cohort(cohort):
    df = pd.read_csv(OUT / f"frozen_{cohort}.csv")
    E = expression(cohort)
    genes = sorted(set(df.gene_a) | set(df.gene_b))
    E = E[[g for g in genes if g in E]].dropna(axis=1)
    E = E.loc[:, E.std() > 0]
    miss = [g for g in genes if g not in E]
    df = df[~df.gene_a.isin(miss) & ~df.gene_b.isin(miss)].reset_index(drop=True)
    ix = {g: n for n, g in enumerate(E)}
    a, b = df.gene_a.map(ix).to_numpy(), df.gene_b.map(ix).to_numpy()
    res = {"cohort": cohort, "tumours": len(E), "genes_without_values": miss}

    def compare(X, keep, boot=N_BOOT):
        """Mean |r|, neighbours minus attention, interval from resampled patients."""
        n, t = (keep & (df.list == "neighbours")).to_numpy(), (keep & (df.list == "attention")).to_numpy()
        if not n.any() or not t.any():
            return None
        f = lambda w=None: (lambda r: (r[n].mean(), r[t].mean()))(absr(X, a, b, w))
        o, rng = f(), np.random.default_rng(0)
        B = np.array([np.subtract(*f(np.bincount(rng.integers(len(X), size=len(X)), minlength=len(X)).astype(float))) for _ in range(boot)]) if boot else None
        out = {"pairs": [int(n.sum()), int(t.sum())], "neighbours": o[0], "attention": o[1], "difference": o[0] - o[1]}
        return out | ({"ci": np.percentile(B, [2.5, 97.5]).tolist(), "p_one_sided": ((B <= 0).sum() + 1) / (boot + 1)} if boot else {})

    X, every = E.to_numpy(float), pd.Series(True, index=df.index)
    res["primary"] = compare(X, every)
    df["abs_r"] = absr(X, a, b)
    df.to_csv(OUT / f"opened_{cohort}.csv", index=False)
    C = np.abs(np.corrcoef(X[:, sorted({*a, *b})].T))
    res["mean_abs_r_all_pairs_of_these_genes"] = float(C[np.triu_indices(len(C), 1)].mean())
    cnt = pd.concat([df.gene_a, df.gene_b])[lambda s: s.index.isin(df.index[df.list != "matched"])].value_counts()
    res["leave_one_gene_out"] = {g: compare(X, (df.gene_a != g) & (df.gene_b != g), 0)["difference"] for g in cnt[cnt >= 5].index}
    # matched comparison: pick minus the mean of its controls, genes of the pick resampled
    M = df[df.list == "matched"].groupby("match_of").abs_r.mean()
    P = df[(df.list == "neighbours") & df["rank"].isin(M.index)]
    d, names = P.abs_r.to_numpy() - M.loc[P["rank"]].to_numpy(), sorted(set(P.gene_a) | set(P.gene_b))
    gi, rng, B = {g: n for n, g in enumerate(names)}, np.random.default_rng(0), []
    for _ in range(N_BOOT):
        c = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
        w = c[P.gene_a.map(gi)] * c[P.gene_b.map(gi)]
        if w.sum():
            B.append((w * d).sum() / w.sum())
    res["matched"] = {"picks": len(P), "controls": int((df.list == "matched").sum()), "pick": P.abs_r.mean(), "control": float(M.loc[P["rank"]].mean()),
                      "difference": d.mean(), "ci": np.percentile(B, [2.5, 97.5]).tolist(), "p_one_sided": (np.sum(np.array(B) <= 0) + 1) / (len(B) + 1)}
    e, loc = entrez(), platform()[1]
    def near(p, q):
        u, v = loc.get(e.get(p)), loc.get(e.get(q))
        return bool(u and v and u[0] == v[0] and abs(u[1] - v[1]) < 1e7)
    res["without same-family pairs"] = compare(X, df.gene_a.str[:3] != df.gene_b.str[:3])
    res["without pairs within 10 Mb"] = compare(X, ~pd.Series([near(p, q) for p, q in zip(df.gene_a, df.gene_b)]))
    res["pairs with no later mention"] = compare(X, df.later_articles == 0)
    res["pairs that became links"] = compare(X, df.later_articles >= 2)
    if cohort == "tcga":
        pu = pd.read_csv(REF / "tcga_absolute_purity.txt", sep="\t")
        pu = pu.assign(p=pu["array"].str[:12]).drop_duplicates("p").set_index("p")["purity"].reindex(E.index)
        st = pd.read_csv(SURV / "targets_ov_tcga.csv").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")["subtype"].reindex(E.index)
        for name, cov in (("adjusted for purity", pu.to_frame()), ("adjusted for subtype", pd.get_dummies(st).astype(float).where(st.notna(), np.nan))):
            o = cov.notna().all(axis=1).to_numpy()
            V = np.c_[np.ones(o.sum()), cov[o].to_numpy(float)]
            Y = X[o] - V @ np.linalg.lstsq(V, X[o], rcond=None)[0]
            res[name] = {"tumours": int(o.sum())} | compare(Y, every)
    S, have = string_scores(set(genes))
    df["exp"] = [S.get(frozenset(p), (0, 0))[0] >= 0.4 for p in zip(df.gene_a, df.gene_b)]
    res["string_experimental_share"] = df.groupby("list").exp.mean().to_dict()
    (OUT / f"result_{cohort}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    _q = np.random.default_rng(0)
    _X, _y, _s = _q.normal(size=(40, 3)), (_q.random(300) < 0.2).astype(int), _q.random(300)
    assert np.allclose(absr(_X, [0], [1]), abs(np.corrcoef(_X.T)[0, 1]))
    _r = auc_ap(_y[np.argsort(-_s)], np.ones(300), -np.sort(-_s))
    assert np.allclose(_r, (roc_auc_score(_y, _s), average_precision_score(_y, _s)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["string", "freeze", "open"])
    ap.add_argument("--cohort", choices=["gse9891", "tcga"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    string_test() if a.step == "string" else freeze(a.cohort) if a.step == "freeze" else open_cohort(a.cohort)
