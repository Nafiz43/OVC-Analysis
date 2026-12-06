#!/usr/bin/env python3
"""Does the co-mention network from older papers predict the gene links of newer papers?

    python temporal_link_validation.py --genes my_genes.csv
    python temporal_link_validation.py --genes my_genes.csv --split-year 2021 --min-articles 3

The network is built only from articles published up to --split-year (same rules as
build_gene_tiers.py). Every pair of its genes that is NOT linked there is a candidate. A
candidate is a "new link" when articles published after --split-year name both genes in one
sentence in at least --min-articles articles. Candidates seen in exactly one later article are
left out (neither new nor absent). Each score ranks the candidates; reported per score:
ROC AUC, average precision, precision of the top 100, and lift (precision / base rate).
    common_neighbours, adamic_adar, resource_allocation   use the network structure
    pref_attachment (degree x degree), popularity (articles naming gene a x gene b)
                                                          baselines: popular genes link more
    popularity + structure   logistic regression on log popularity, log degrees and the three
                             structure scores, scored out of fold (5-fold CV over the candidates)
The network is useful for prediction when structure beats popularity, or adds to it
(popularity + structure above a logistic model on popularity alone).
Publication year: the "**Publication Year:**" line of the Markdown header, else a year in the
source file name; articles with no year (or a year after this one) are left out.
--bootstrap N: paired gene bootstrap (resample genes, weight each pair by the product of its genes'
counts) of AUC(popularity + structure) - AUC(popularity): 95% CI and one-sided p.
--string FILE (string_network.tsv from validate_gene_modules.py): the same comparison with
"pair is a known STRING interaction (experiments or databases >= 0.4)" as the label.
--seeds A,B,C: tier features (each gene's distance from the nearest seed in the older network;
no path = one past the last ring; pair = smaller and larger tier). Adds the models
"popularity + tiers" and "popularity + structure + tiers", tests both gains with the gene
bootstrap, and writes temporal_tier_pairs.csv (new-link rate, observed / expected by tier pair)
and temporal_tiers.png.
Output: <out>/temporal_links.csv (the scores table) and _top.csv (the 100 best candidates of the best score).
"""
import argparse
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from react_gpt.text import GENE_SYMBOL_RE, co_mentions
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from tqdm import tqdm

from build_gene_tiers import link_graph, read_genes, shells
from ovc_common import HGSOC_DIR, MD_DIR

THIS_YEAR = date.today().year


def article_year(text):
    head = text[:3000]
    for pat in (r"\*\*Publication Year:\*\*\s*((?:19|20)\d\d)", r"\*\*Source File:\*\*\s*`(?:.*?[-_/])?((?:19|20)\d\d)[-_]"):
        m = re.search(pat, head)
        if m and 1900 < int(m.group(1)) <= THIS_YEAR:
            return int(m.group(1))
    return None


def tier_report(out, y, t_lo, t_hi, scores, split_year):
    """New-link rate and observed / expected (popularity model) by tier pair, and the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cap = 3                                       # tiers above 3 (and no path) share one cell
    lo, hi = np.minimum(t_lo, cap).astype(int), np.minimum(t_hi, cap).astype(int)
    df = pd.DataFrame({"tier_lo": lo, "tier_hi": hi, "new": y, "expected": scores["popularity (logistic, CV)"]})
    # the CV logistic model is class-balanced, so rescale its probabilities to the real base rate
    df["expected"] *= y.sum() / df["expected"].sum()
    t = df.groupby(["tier_lo", "tier_hi"]).agg(pairs=("new", "size"), new_links=("new", "sum"),
                                               expected=("expected", "sum")).reset_index()
    t["rate"] = t.new_links / t.pairs
    t["obs_over_exp"] = t.new_links / t.expected
    t.to_csv(out / "temporal_tier_pairs.csv", index=False)
    print(t.round(4).to_string(index=False))

    lab = [f"T{k}" for k in range(cap)] + [f"T{cap}+"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for a_, col, title, fmt in ((ax[0], "rate", "New-link rate after %d (log colour)" % split_year, "{:.2%}"),
                                (ax[1], "obs_over_exp", "Observed / expected from popularity (log colour)", "{:.1f}x")):
        M = np.full((cap + 1, cap + 1), np.nan)
        for r in t.itertuples():
            M[r.tier_hi, r.tier_lo] = getattr(r, col)
        from matplotlib.colors import LogNorm
        norm = LogNorm(5e-4, 0.2, clip=True) if col == "rate" else LogNorm(0.25, 4, clip=True)
        a_.imshow(M, cmap="Blues" if col == "rate" else "RdBu_r", norm=norm)
        for (i, j), v in np.ndenumerate(M):
            if not np.isnan(v):
                n = t[(t.tier_hi == i) & (t.tier_lo == j)].iloc[0]
                dark = norm(v) > 0.75 or (col != "rate" and norm(v) < 0.15)
                a_.text(j, i, fmt.format(v) + f"\n{int(n.new_links)}/{int(n.pairs):,}", ha="center", va="center",
                        fontsize=8, color="white" if dark else "black")
        a_.set_xticks(range(cap + 1), lab); a_.set_yticks(range(cap + 1), lab)
        a_.set_xlabel("tier of the gene nearer the seeds"); a_.set_ylabel("tier of the other gene"); a_.set_title(title)
    names = ["popularity (logistic, CV)", "popularity + tiers (logistic, CV)",
             "popularity + structure (logistic, CV)", "popularity + structure + tiers (logistic, CV)"]
    order = np.argsort(-np.column_stack([scores[n] for n in names]), axis=0, kind="stable")
    k = np.arange(1, 1001)
    for c, n in enumerate(names):
        found = np.cumsum(y[order[:1000, c]])
        ax[2].plot(k, found, label=f"{n.replace(' (logistic, CV)', '')} (AUC {roc_auc_score(y, scores[n]):.3f})")
    ax[2].plot(k, k * y.mean(), "k:", label="random")
    ax[2].set_xlabel("top-k predicted pairs"); ax[2].set_ylabel("new links found")
    ax[2].set_title("Discoveries found in the top predictions"); ax[2].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "temporal_tiers.png", dpi=160)
    print(f"-> {out / 'temporal_tier_pairs.csv'}, temporal_tiers.png")


def seed_controls(a, seeds, nodes, pop, y, scores, tier_features, score_with_tiers):
    """Tier gain (AUC popularity + tiers - AUC popularity) of the given seeds vs control seed sets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng, n, base = np.random.default_rng(0), len(seeds), roc_auc_score(y, scores["popularity (logistic, CV)"])
    ix = {g: i for i, g in enumerate(nodes)}
    decile = pd.qcut(pd.Series(pop).rank(method="first"), 10, labels=False).values
    others = np.array([g for g in nodes if g not in seeds])
    sets = [("given", seeds), ("popular", [nodes[i] for i in np.argsort(-pop, kind="stable")[:n]])]
    sets += [("random", list(rng.choice(nodes, n, replace=False))) for _ in range(a.seed_controls)]
    for _ in range(a.seed_controls):          # each given seed -> a random non-seed gene of its popularity decile
        s = []
        for g in seeds:
            pool = [x for x in others if decile[ix[x]] == decile[ix[g]] and x not in s]
            s.append(rng.choice(pool))
        sets.append(("popularity-matched", s))
    rows = []
    for kind, s in tqdm(sets, desc="seed sets"):
        lo, hi, _ = tier_features(s)
        touch = lo == 0
        exp = scores["popularity (logistic, CV)"] * y.sum() / scores["popularity (logistic, CV)"].sum()
        rows.append({"kind": kind, "seeds": ",".join(s), "tier_gain": roc_auc_score(y, score_with_tiers(lo, hi)) - base,
                     "seed_pairs": int(touch.sum()), "seed_pair_new_links": int(y[touch].sum()),
                     "seed_pair_obs_over_exp": y[touch].sum() / exp[touch].sum()})
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "temporal_seed_controls.csv", index=False)
    g = df[df.kind == "given"].iloc[0]
    print(df.groupby("kind")[["tier_gain", "seed_pair_obs_over_exp"]].describe().round(4).T.to_string())
    for kind in ("random", "popularity-matched"):
        c = df[df.kind == kind]
        p = ((c.tier_gain >= g.tier_gain).sum() + 1) / (len(c) + 1)
        print(f"given seeds gain {g.tier_gain:+.4f} vs {kind}: median {c.tier_gain.median():+.4f}, empirical p = {p:.4f}")
    print(f"popular seeds: {df[df.kind == 'popular'].iloc[0].seeds}, gain {df[df.kind == 'popular'].iloc[0].tier_gain:+.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a_, col, xl in ((ax[0], "tier_gain", "AUC gain from tiers over popularity"),
                        (ax[1], "seed_pair_obs_over_exp", "new links on seed pairs, observed / expected")):
        bins = np.linspace(df[col].min(), df[col].max(), 30)
        for kind, c in (("random", "#a1a7ad"), ("popularity-matched", "#74a9cf")):
            a_.hist(df[df.kind == kind][col], bins=bins, color=c, alpha=0.7, label=f"{kind} seeds ({a.seed_controls} sets)")
        for kind, c in (("given", "#c92a2a"), ("popular", "#2b8a3e")):
            a_.axvline(df[df.kind == kind][col].iloc[0], color=c, lw=2, label=f"{kind} seeds")
        a_.set_xlabel(xl); a_.set_ylabel("seed sets")
    ax[1].legend(fontsize=8, frameon=False, loc="upper center")
    ax[0].set_title(f"Tiers and new links after {a.split_year}: which seeds?")
    fig.tight_layout()
    fig.savefig(a.out / "temporal_seed_controls.png", dpi=160)
    print(f"-> {a.out / 'temporal_seed_controls.csv'}, temporal_seed_controls.png")


def time_to_discovery(a, nodes, A, deg, pop, pairs, years, seed_sets, gene_tiers, n_boot=200, cap=3):
    """Years until each unlinked pair of the older network becomes a link (its --min-articles-th later
    article), by pair tier (smaller tier of the two genes, capped at `cap`). Cox HR per tier step,
    adjusted for popularity and degree, with a gene bootstrap CI; Kaplan-Meier curves; figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import warnings
    from lifelines import CoxPHFitter, KaplanMeierFitter
    warnings.filterwarnings("ignore")          # lifelines warns on non-integer bootstrap weights
    yrs, end = np.array(years), max(years)
    iu, ju = np.triu_indices(len(nodes), 1)
    cand = A[iu, ju] == 0
    iu, ju = iu[cand], ju[cand]
    disc = np.full(len(iu), np.nan)
    for k, (i, j) in enumerate(zip(iu, ju)):
        later = np.sort([yrs[t] for t in pairs.get((nodes[i], nodes[j]), ()) if yrs[t] > a.split_year])
        if len(later) >= a.min_articles:
            disc[k] = later[a.min_articles - 1]
    event = ~np.isnan(disc)
    T = np.where(event, disc, end) - a.split_year
    base = pd.DataFrame({"T": T, "E": event.astype(int),
                         "pop_lo": np.log1p(np.minimum(pop[iu], pop[ju])), "pop_hi": np.log1p(np.maximum(pop[iu], pop[ju])),
                         "deg_lo": np.log1p(np.minimum(deg[iu], deg[ju])), "deg_hi": np.log1p(np.maximum(deg[iu], deg[ju]))})
    print(f"time to discovery: {len(T):,} candidate pairs, {event.sum()} discovered {a.split_year + 1}-{end}")
    rng = np.random.default_rng(0)
    boots = [np.bincount(rng.integers(len(nodes), size=len(nodes)), minlength=len(nodes)).astype(float) for _ in range(n_boot)]
    def hr(df, w=None):
        d = df if w is None else df.assign(w=w)[w > 0]
        m = CoxPHFitter(penalizer=0.01).fit(d, "T", "E", weights_col=None if w is None else "w", robust=False)
        return float(np.exp(m.params_["tier"]))
    rows, hrs, curves = [], {}, {}
    for name, seeds in seed_sets.items():
        t = gene_tiers(seeds)
        tier = np.minimum(np.minimum(t[iu], t[ju]), cap)
        df = base.assign(tier=tier)
        hrs[name] = (hr(df), np.array([hr(df, c[iu] * c[ju]) for c in tqdm(boots, desc=f"bootstrap {name}")]))
        lo, hi = np.percentile(hrs[name][1], [2.5, 97.5])
        p_boot = ((hrs[name][1] >= 1).sum() + 1) / (n_boot + 1)
        print(f"{name} seeds {seeds}: HR per tier step {hrs[name][0]:.3f} (95% CI {lo:.3f} to {hi:.3f}), "
              f"bootstrap one-sided p = {p_boot:.4f}")
        for k in range(cap + 1):
            m = tier == k
            km = KaplanMeierFitter().fit(T[m], event[m])
            curves[(name, k)] = km
            rows.append({"seeds": name, "tier": k, "pairs": int(m.sum()), "discovered": int(event[m].sum()),
                         "median_years_if_discovered": float(np.median(T[m & event])) if event[m].any() else None,
                         "mean_years_if_discovered": float(np.mean(T[m & event])) if event[m].any() else None,
                         "discovered_by_end": float(1 - km.survival_function_.iloc[-1, 0]),
                         "hr_per_tier": hrs[name][0], "hr_ci_lo": lo, "hr_ci_hi": hi, "hr_p_boot": p_boot})
    d = hrs["hand"][1] - hrs["popular"][1]
    print(f"HR hand - HR popular: {hrs['hand'][0] - hrs['popular'][0]:+.3f} (95% CI {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})")
    out = pd.DataFrame(rows)
    out.to_csv(a.out / "temporal_time_to_discovery.csv", index=False)
    print(out.round(3).to_string(index=False))

    lab = [f"T{k}" for k in range(cap)] + [f"T{cap}+"]
    color = {"hand": "#c92a2a", "popular": "#2b8a3e"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for off, name in ((-0.18, "hand"), (0.18, "popular")):
        t = gene_tiers(seed_sets[name])
        tier = np.minimum(np.minimum(t[iu], t[ju]), cap)
        data = [T[(tier == k) & event] for k in range(cap + 1)]
        pos = np.arange(cap + 1) + off
        ax[0].boxplot([x if len(x) else [np.nan] for x in data], positions=pos, widths=0.3, showfliers=False,
                      medianprops={"color": color[name]}, boxprops={"color": color[name]},
                      whiskerprops={"color": color[name]}, capprops={"color": color[name]})
        for p_, x in zip(pos, data):
            ax[0].scatter(p_ + rng.uniform(-0.08, 0.08, len(x)), x + rng.uniform(-0.15, 0.15, len(x)),
                          s=6, alpha=0.35, color=color[name])
        ax[0].plot([], [], color=color[name], label=f"{name} seeds (HR per tier {hrs[name][0]:.2f})")
        for k in range(cap + 1):
            ax[0].text(pos[k], end - a.split_year + 0.6, f"{len(data[k])}", ha="center", fontsize=7, color=color[name])
    ax[0].set_xticks(range(cap + 1), lab); ax[0].set_ylim(0, end - a.split_year + 1.2)
    ax[0].set_xlabel("pair tier (the gene nearer the seeds)"); ax[0].set_ylabel(f"years after {a.split_year} until the link")
    ax[0].set_title("Time to discovery (discovered pairs; count on top)"); ax[0].legend(fontsize=8, frameon=False, loc="lower right")
    for a_, name in ((ax[1], "hand"), (ax[2], "popular")):
        for k, c in zip(range(cap + 1), ["#08306b", "#2171b5", "#6baed6", "#bdd7e7"]):
            km = curves[(name, k)]
            a_.step(km.survival_function_.index, 1 - km.survival_function_.iloc[:, 0], where="post", color=c, lw=2, label=lab[k])
        a_.set_yscale("log"); a_.set_ylim(1e-4, 1)
        a_.set_xlabel(f"years after {a.split_year}"); a_.set_ylabel("share of pairs linked (log)")
        a_.set_title(f"Cumulative discovery by tier: {name} seeds"); a_.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(a.out / "temporal_time_to_discovery.png", dpi=160)
    print(f"-> {a.out / 'temporal_time_to_discovery.csv'}, temporal_time_to_discovery.png")


def seed_compare(a, seeds, nodes, ix, W, pop, y, iu, ju, scores, tier_features, score_with):
    """AUC gain over popularity of shortest-path tiers vs all-path walk profiles, per seed set.
    Walk profile of a gene: w_k = sum over seeds of (W^k)[seed, gene], k = 1..3 (W weighted by articles);
    pair features: log1p of the smaller and the larger w_k of the two genes."""
    base = roc_auc_score(y, scores["popularity (logistic, CV)"])
    Wk = [W, W @ W, W @ W @ W]
    def walk_cols(s):
        sv = np.zeros(len(nodes)); sv[[ix[g] for g in s]] = 1
        cols = []
        for M in Wk:
            w = np.log1p(sv @ M)
            cols += [np.minimum(w[iu], w[ju]), np.maximum(w[iu], w[ju])]
        return cols
    rng = np.random.default_rng(0)
    sets = [("hand", seeds), ("popular", [nodes[i] for i in np.argsort(-pop, kind="stable")[:len(seeds)]])]
    sets += [("random", list(rng.choice(nodes, len(seeds), replace=False))) for _ in range(a.seed_compare)]
    rows = []
    for kind, s in tqdm(sets, desc="seed sets"):
        lo, hi, _ = tier_features(s)
        rows.append({"split": a.split_year, "kind": kind, "seeds": ",".join(s),
                     "tier_gain": roc_auc_score(y, score_with([lo, hi])) - base,
                     "walk_gain": roc_auc_score(y, score_with(walk_cols(s))) - base})
    df = pd.DataFrame(rows)
    df["structure_gain"] = roc_auc_score(y, scores["popularity + structure (logistic, CV)"]) - base
    df["popularity_auc"] = base
    df.to_csv(a.out / "temporal_seed_compare.csv", index=False)
    print(df.groupby("kind")[["tier_gain", "walk_gain", "structure_gain"]].mean().round(4).to_string())
    print(f"-> {a.out / 'temporal_seed_compare.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", type=Path, required=True, help='CSV with a "gene" column')
    ap.add_argument("--exclude", default="")
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--unit", choices=["sentence", "paragraph"], default="sentence")
    ap.add_argument("--min-articles", type=int, default=2)
    ap.add_argument("--split-year", type=int, default=2022, help="last year of the 'older' papers")
    ap.add_argument("--out", type=Path, default=HGSOC_DIR)
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--strict", action="store_true", help="baseline also gets the pair's older co-mention count (0 or 1)")
    ap.add_argument("--seeds", help="comma-separated seed genes: add tier features (distance from the seeds)")
    ap.add_argument("--seed-controls", type=int, default=0,
                    help="with --seeds: compare them with N random seed sets, N popularity-matched sets and the most-named genes")
    ap.add_argument("--time-to-discovery", action="store_true",
                    help="with --seeds: years until each candidate pair becomes a link, by tier, for the given and the most-named seeds (Cox + figure)")
    ap.add_argument("--seed-compare", type=int, default=0,
                    help="with --seeds: tiers vs all-path walk profiles for the given, the most-named and N random seed sets")
    ap.add_argument("--string", type=Path, help="string_network.tsv cached by validate_gene_modules.py")
    a = ap.parse_args()

    genes = read_genes(a.genes) - {g.strip() for g in a.exclude.split(",")}
    texts, years = [], []
    for f in sorted(a.md_dir.glob("*.md")):
        t = f.read_text(encoding="utf-8", errors="ignore")
        y = article_year(t)
        if y:
            texts.append(t)
            years.append(y)
    old = np.array(years) <= a.split_year
    pairs = co_mentions(texts, genes, a.unit)
    n_old = {p: sum(old[i] for i in arts) for p, arts in pairs.items()}
    n_new = {p: len(arts) - n_old[p] for p, arts in pairs.items()}

    # network of the older papers
    linked = {p for p, c in n_old.items() if c >= a.min_articles}
    nodes = sorted({g for p in linked for g in p})
    ix = {g: i for i, g in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for u, v in linked:
        A[ix[u], ix[v]] = A[ix[v], ix[u]] = 1
    deg = A.sum(1)
    art = dict.fromkeys(nodes, 0)                    # older articles naming each gene
    for t, o in zip(texts, old):
        if o:
            for g in set(GENE_SYMBOL_RE.findall(t)) & set(nodes):
                art[g] += 1
    pop = np.array([art[g] for g in nodes], float)
    cn = A @ A
    aa = A @ np.diag(1 / np.log(np.maximum(deg, 2))) @ A
    ra = A @ np.diag(1 / np.maximum(deg, 1)) @ A

    iu, ju = np.triu_indices(len(nodes), 1)
    cand = A[iu, ju] == 0
    iu, ju = iu[cand], ju[cand]
    later = np.array([n_new.get((nodes[i], nodes[j]), 0) for i, j in zip(iu, ju)])
    keep = later != 1                                # one later article: undecided, left out
    iu, ju, y = iu[keep], ju[keep], (later[keep] >= a.min_articles).astype(int)
    scores = {"common_neighbours": cn[iu, ju], "adamic_adar": aa[iu, ju], "resource_allocation": ra[iu, ju],
              "pref_attachment": deg[iu] * deg[ju], "popularity": pop[iu] * pop[ju]}
    def cv_score(cols, lab=None):
        lab = y if lab is None else lab
        X = np.log1p(np.column_stack(cols))
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        return cross_val_predict(model, X, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]

    def gene_bootstrap(lab, s_new, s_old, n):
        """AUC(s_new) - AUC(s_old), its 95% CI and one-sided p over n gene resamples."""
        rng, diff = np.random.default_rng(0), []
        for _ in range(n):
            c = np.bincount(rng.integers(len(nodes), size=len(nodes)), minlength=len(nodes)).astype(float)
            w = c[iu] * c[ju]
            if lab[w > 0].min() == lab[w > 0].max():
                continue
            diff.append(roc_auc_score(lab, s_new, sample_weight=w) - roc_auc_score(lab, s_old, sample_weight=w))
        diff = np.array(diff)
        d = roc_auc_score(lab, s_new) - roc_auc_score(lab, s_old)
        return d, np.percentile(diff, 2.5), np.percentile(diff, 97.5), ((diff <= 0).sum() + 1) / (len(diff) + 1)
    struct = [scores["common_neighbours"], scores["adamic_adar"], scores["resource_allocation"]]
    popcols = [pop[iu], pop[ju], deg[iu], deg[ju]]
    if a.strict:   # stricter baseline: was the pair already named together once?
        popcols.append(np.array([n_old.get((nodes[i], nodes[j]), 0) for i, j in zip(iu, ju)], float))
    scores["popularity (logistic, CV)"] = cv_score(popcols)
    scores["popularity + structure (logistic, CV)"] = cv_score(popcols + struct)
    old_graph = link_graph({p: [i for i in arts if old[i]] for p, arts in pairs.items()}, a.min_articles)

    def tier_features(seeds):
        """Smaller and larger tier of each candidate pair (tier = distance from the nearest seed)."""
        rings = shells(old_graph, seeds, len(nodes))
        tier = np.full(len(nodes), len(rings), float)          # no path: one past the last ring
        for k, ring in enumerate(rings):
            tier[[ix[g] for g in ring]] = k
        return np.minimum(tier[iu], tier[ju]), np.maximum(tier[iu], tier[ju]), tier

    if a.seeds:
        seeds = [g.strip() for g in a.seeds.split(",") if g.strip() in ix]
        t_lo, t_hi, tier = tier_features(seeds)
        print(f"seeds {seeds}; genes per tier: {np.bincount(tier.astype(int)).tolist()}")
        scores["popularity + tiers (logistic, CV)"] = cv_score(popcols + [t_lo, t_hi])
        scores["popularity + structure + tiers (logistic, CV)"] = cv_score(popcols + struct + [t_lo, t_hi])
    base = y.mean()
    rows = []
    for name, s in scores.items():
        top = np.argsort(-s, kind="stable")[:100]
        rows.append({"score": name, "auc": roc_auc_score(y, s), "avg_precision": average_precision_score(y, s),
                     "precision_top100": y[top].mean(), "lift_top100": y[top].mean() / base})
    df = pd.DataFrame(rows)
    print(f"{len(texts)} articles with a year ({int(old.sum())} up to {a.split_year}, {int((~old).sum())} after); "
          f"older network: {len(nodes)} genes, {len(linked)} links")
    print(f"{len(y):,} candidate pairs, {int(y.sum())} became links after {a.split_year} (base rate {base:.4%})")
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "temporal_links.csv", index=False)
    best = df.loc[df["auc"].idxmax(), "score"]
    top = np.argsort(-scores[best], kind="stable")[:100]
    pd.DataFrame({"gene_a": [nodes[i] for i in iu[top]], "gene_b": [nodes[j] for j in ju[top]],
                  best: scores[best][top], "later_articles": later[keep][top], "new_link": y[top]}
                 ).to_csv(a.out / "temporal_links_top.csv", index=False)
    print(f"-> {a.out / 'temporal_links.csv'}, temporal_links_top.csv (top 100 by {best})")
    tests = []
    if a.seeds and a.seed_controls:
        seed_controls(a, seeds, nodes, pop, y, scores, tier_features, lambda lo, hi: cv_score(popcols + [lo, hi]))
    if a.seeds and a.seed_compare:
        W = np.zeros_like(A)
        for u, v in linked:
            W[ix[u], ix[v]] = W[ix[v], ix[u]] = n_old[(u, v)]
        seed_compare(a, seeds, nodes, ix, W, pop, y, iu, ju, scores, tier_features,
                     lambda cols: cv_score(popcols + cols))
    if a.seeds and a.time_to_discovery:
        popular = [nodes[i] for i in np.argsort(-pop, kind="stable")[:len(seeds)]]
        time_to_discovery(a, nodes, A, deg, pop, pairs, years, {"hand": seeds, "popular": popular},
                          lambda s: tier_features(s)[2])
    if a.seeds:
        tier_report(a.out, y, t_lo, t_hi, scores, a.split_year)
        tests.append(("H8 tiers beyond popularity", y, scores["popularity + tiers (logistic, CV)"], scores["popularity (logistic, CV)"]))
        tests.append(("H8b tiers beyond popularity + structure", y, scores["popularity + structure + tiers (logistic, CV)"],
                      scores["popularity + structure (logistic, CV)"]))
    if a.bootstrap:
        tests.append(("future literature links", y, scores["popularity + structure (logistic, CV)"], scores["popularity (logistic, CV)"]))
    if a.string:
        net = pd.read_csv(a.string, sep="\t")
        net = net[(net["escore"] >= 0.4) | (net["dscore"] >= 0.4)]
        known = {frozenset(p) for p in zip(net["a"], net["b"])}
        lab = np.array([frozenset((nodes[i], nodes[j])) in known for i, j in zip(iu, ju)], int)
        print(f"STRING label: {lab.sum()} of {len(lab):,} candidate pairs are known interactions ({lab.mean():.3%})")
        s_p, s_ps = cv_score(popcols, lab), cv_score(popcols + struct, lab)
        print(f"  AUC popularity {roc_auc_score(lab, s_p):.4f}, popularity + structure {roc_auc_score(lab, s_ps):.4f}, "
              f"resource allocation alone {roc_auc_score(lab, scores['resource_allocation']):.4f}")
        tests.append(("known STRING interactions", lab, s_ps, s_p))
    for name, lab, s1, s0 in tests:
        d, lo, hi, p = gene_bootstrap(lab, s1, s0, a.bootstrap or 2000)
        print(f"{name}: AUC gain from structure {d:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), one-sided p = {p:.4f}")


if __name__ == "__main__":
    main()
