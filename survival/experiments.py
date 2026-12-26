"""Gated experiment runner for literature gene panels (plan: experiment_plan.json).

    python experiments.py --level 1                 # run Level 1, write data/experiments/level1.{csv,md}
    python experiments.py --level 2                 # runs only on the families that passed Level 1
    python experiments.py --level 3                 # runs only on the Level 2 winner
    python experiments.py --level 1 --dry-run       # list the configurations and panel sizes, no CV
    python experiments.py --level 1 --n-null 5      # quick smoke test (report is marked as such)
    python experiments.py --level 1 --target platinum --out data/experiments_platinum
                                                    # another outcome (os, pfs, dss, platinum, subtype;
                                                    # see survival_cv.TARGETS); "C" is then that target's score

Every configuration builds a gene panel with code/build_gene_tiers.py (seeds -> tiers by a
ranking metric), scores it as the out-of-fold C-index of a ridge Cox model on the panel plus
the clinical covariates, and compares it with random gene panels of the same size (built the
same way, cached per size in data/experiments/nulls/ and shared by all configurations).
A configuration passes its level's gate when, after the level's multiple-testing correction,
    gain over the random-panel median >= min_gain, q <= max_q,
    at least min_repeats of the CV repeats beat that median, and
    (with clinical covariates) C - clinical-only C >= min_gain_vs_clinical.
Clinical covariates are not penalized; only the gene features are shrunk.
Control configurations (random ranking) must fail; if one passes, the level is flagged.
"""
import argparse
import hashlib
import itertools
import json
from datetime import date

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import false_discovery_control

import build_tiers as bt
from build_gene_tiers import random_seeds, top_mentioned
from survival_cv import DATA, HERE, Cohort

OUT = DATA / "experiments"   # --out changes it (e.g. for smoke tests)
CFG_KEYS = ["family", "metric", "unit", "min_articles", "context", "seeds", "per_tier", "tiers"]


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, default=str).encode()).hexdigest()[:12]


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); q = np.empty_like(p); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j])); q[j] = run
    return q


class Runner:
    def __init__(self, plan, n_null=None, target=None):
        self.plan = plan
        c = plan["cohort"]
        self.target = target or c.get("target", "os")
        self.co = Cohort(tuple(c["omics"]), c["repeats"], clinical=c["clinical"], target=self.target)
        self.clinical = c["clinical"]
        self.genes = bt.vocab(tuple(o for o in c["omics"] if o != "MUT"))
        self.n_null = n_null or plan["null"]["n"]
        self.universe = self.co.universe()
        self.nulls, self.cohort = {}, self.co.fingerprint()
        self.clin_c = self.co.cv_c([], True) if self.clinical else None

    # ---------- panels ----------
    def seeds(self, cfg):
        prog = cfg["context"] == "survival"
        if cfg["seeds"] == "fixed":
            return list(bt.T0)
        if cfg["seeds"] == "top":
            return top_mentioned(bt.texts(), self.genes, 10, cfg["unit"], bt.PROG if prog else None)
        if cfg["seeds"].startswith("random:"):
            return random_seeds(bt.pairs(cfg["unit"], prog, self.genes), cfg["min_articles"], 10, int(cfg["seeds"][7:]))
        raise ValueError(cfg["seeds"])

    def panel(self, cfg):
        tiers = bt.build(self.genes, cfg["unit"], cfg["min_articles"], cfg["context"] == "survival",
                         self.seeds(cfg), cfg["metric"], cfg["per_tier"], max(cfg["tiers"]))
        got = [k for k in cfg["tiers"] if f"T{k}" in tiers]
        genes = [g for k in got for g in tiers[f"T{k}"]]
        return self.co.eligible(list(dict.fromkeys(genes))), got

    # ---------- nulls ----------
    def null(self, size):
        if size not in self.nulls:
            key = digest({"cohort": self.cohort, "universe": self.universe, "n": self.n_null, "size": size, "omics": self.co.omic_names,
                          "clinical": self.clinical, "repeats": len(self.co.folds),
                          **({"target": self.target} if self.target != "os" else {})})
            tgt = "" if self.target == "os" else "_" + self.target
            f = OUT / "nulls" / f"null_{'-'.join(self.co.omic_names)}{'_clin' if self.clinical else ''}{tgt}_{size}.npz"
            if f.exists() and str(np.load(f)["key"]) == key:
                self.nulls[size] = np.load(f)["null"]
            else:
                print(f"  computing null for {size} genes ({self.n_null} random panels)")
                rng = np.random.default_rng(size)
                draws = [list(rng.choice(self.universe, size, replace=False)) for _ in range(self.n_null)]
                self.nulls[size] = np.array(Parallel(n_jobs=-1)(delayed(self.co.cv_c)(d, self.clinical) for d in draws))
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(f, null=self.nulls[size], key=key)
        return self.nulls[size]

    # ---------- one configuration ----------
    def evaluate(self, cfg, dry=False):
        genes, got = self.panel(cfg)
        row = {**{k: cfg.get(k) for k in CFG_KEYS}, "tiers_built": got, "n_genes": len(genes), "genes": " ".join(genes)}
        if dry:
            return row
        if not genes:   # the tiers could not be built (ring too small): counts as a failed test
            return {**row, "C": np.nan, "null_median": np.nan, "gain": np.nan, "p": 1.0, "repeats_above": 0,
                    "gain_vs_clinical": np.nan, "config": json.dumps(cfg)}
        folds = self.co.cv_folds(genes, self.clinical)
        reps = np.array(folds).reshape(-1, 5).mean(1)
        nd = self.null(len(genes))
        c = float(np.mean(folds))
        return {**row, "C": round(c, 4), "null_median": round(float(np.median(nd)), 4),
                "gain": round(c - float(np.median(nd)), 4), "p": ((nd >= c).sum() + 1) / (len(nd) + 1),
                "repeats_above": int((reps > np.median(nd)).sum()),
                "gain_vs_clinical": round(c - self.clin_c, 4) if self.clinical else np.nan, "config": json.dumps(cfg)}


def apply_gate(df, gate, correction, test_mask):
    df["q"] = np.nan
    if test_mask.any():
        p = df.loc[test_mask, "p"].to_numpy()
        df.loc[test_mask, "q"] = holm(p) if correction == "holm" else false_discovery_control(np.clip(p, 1e-12, 1))
    df["pass"] = (df["gain"] >= gate["min_gain"]) & (df["q"] <= gate["max_q"]) & (df["repeats_above"] >= gate["min_repeats"])
    if "min_gain_vs_clinical" in gate and df["gain_vs_clinical"].notna().any():
        df["pass"] &= df["gain_vs_clinical"] >= gate["min_gain_vs_clinical"]
    return df


def configs_for(level, plan):
    d, L = plan["defaults"], plan["levels"][str(level)]
    if level == 1:
        return [{**d, **c} for c in L["configs"]]
    prev = pd.read_csv(OUT / f"level{level - 1}.csv")
    if level == 2:
        fams = prev[prev["pass"] & ~prev["control"]]["family"].tolist()
        g = L["grid"]
        return [{**d, "family": f, "metric": m, "unit": u, "min_articles": a, "context": c}
                for f in fams for m, u, a, c in itertools.product(plan["families"][f], g["unit"], g["min_articles"], g["context"])]
    if level == 3:
        win = prev[prev["advance"]]
        if win.empty:
            return []
        base = json.loads(win.iloc[0]["config"])
        return ([{**base, **v} for v in L["variants"]] +
                [{**base, "seeds": f"random:{i}", "random_seed_ref": True} for i in range(L["random_seed_sets"])])
    raise SystemExit("Level 4 is not automated yet: " + plan["levels"]["4"]["note"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--plan", default=str(HERE / "experiment_plan.json"))
    ap.add_argument("--n-null", type=int, help="override the plan's null size (smoke tests only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", help="output folder (default survival/data/experiments)")
    ap.add_argument("--target", help="outcome, overrides the plan's cohort.target (default os)")
    a = ap.parse_args()
    global OUT
    if a.out:
        from pathlib import Path
        OUT = Path(a.out)
    raw = open(a.plan, "rb").read()
    plan, plan_hash = json.loads(raw), hashlib.sha256(raw).hexdigest()[:12]
    L = plan["levels"][str(a.level)]
    cfgs = configs_for(a.level, plan)
    if not cfgs:
        msg = f"Level {a.level}: nothing passed Level {a.level - 1}, so this level does not run."
        print(msg)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"level{a.level}.md").write_text(f"# Level {a.level}\n\n{msg}\n")
        return
    run = Runner(plan, a.n_null, a.target)
    print(f"Level {a.level}: {L['question']}  ({len(cfgs)} configurations)")
    rows = [dict(run.evaluate(c, a.dry_run), control=bool(c.get("control")), random_seed_ref=bool(c.get("random_seed_ref")))
            for c in cfgs]
    df = pd.DataFrame(rows)
    if a.dry_run:
        print(df[["family", "metric", "unit", "min_articles", "context", "seeds", "per_tier", "tiers", "tiers_built", "n_genes"]].to_string(index=False))
        return
    test = ~df["control"] & ~df["random_seed_ref"]
    df = apply_gate(df, L["gate"], L["correction"], test)
    notes = []
    ctrl = df[df["control"]]
    if (ctrl["gain"] >= L["gate"]["min_gain"]).any() and (ctrl["p"] <= L["gate"]["max_q"]).any():
        notes.append("WARNING: the control (random ranking) also beats random genes, so a pass is not specific to the ranking.")
        df.loc[test, "pass"] = False
    df["pass"] = df["pass"] & test
    df["advance"] = False
    if a.level == 2 and df["pass"].any():
        df.loc[df[df["pass"]]["gain"].idxmax(), "advance"] = True
    if a.level == 3:
        refs = df[df["random_seed_ref"]]
        ref, base = refs["C"].dropna().to_numpy(), refs.iloc[0]          # random-seed runs keep the winner's tiers and size
        for s in ("fixed", "top"):
            m = test & (df["seeds"] == s) & (df["tiers"].astype(str) == str(base["tiers"])) & (df["per_tier"] == base["per_tier"])
            if m.any() and len(ref):
                pct = 100 * (ref < df[m]["C"].iloc[0]).mean()
                notes.append(f"Seeds '{s}': C beats {pct:.0f}% of {len(ref)} random seed sets "
                             f"({'seeds matter' if pct >= L['gate']['seed_percentile'] else 'no evidence that the seeds matter'}).")
        t = [df[test & (df["tiers"].astype(str) == str([k]))]["C"] for k in (1, 2, 3)]
        if all(len(x) for x in t):
            c3 = [x.iloc[0] for x in t]
            slope = np.polyfit([1, 2, 3], c3, 1)[0]
            nd = run.null(int(base["per_tier"]))
            null_slopes = np.polyfit([1, 2, 3], np.random.default_rng(1).choice(nd, (20000, 3)).T, 1)[0]
            notes.append(f"Gradient T1->T3: slope {slope:+.4f} C per tier; p(closer tiers predict better) = {(null_slopes <= slope).mean():.3f}.")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"level{a.level}.csv", index=False)
    cols = ["family", "metric", "unit", "min_articles", "context", "seeds", "per_tier", "tiers", "n_genes",
            "C", "null_median", "gain", "gain_vs_clinical", "p", "q", "repeats_above", "pass", "advance"]
    smoke = f" SMOKE TEST: {run.n_null} null panels, not the plan's {plan['null']['n']}." if a.n_null else ""
    report = (f"# Level {a.level}: {L['question']}\n\nRun {date.today()} · plan hash {plan_hash} · "
              f"target {run.target} · {len(run.co.pts)} patients · clinical-only score = {run.clin_c:.3f} (unpenalized) · "
              f"{run.n_null} null panels per size · gate {L['gate']} · correction {L['correction']}.{smoke}\n\n"
              + "```\n" + df[[c for c in cols if c in df]].to_string(index=False) + "\n```\n\n" + "\n".join(f"- {n}" for n in notes)
              + f"\n\n**Passed: {int(df['pass'].sum())} of {int(test.sum())}.**\n")
    (OUT / f"level{a.level}.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
