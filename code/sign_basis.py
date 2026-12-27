#!/usr/bin/env python3
"""Which signed effects rest on a mutation, and does a loss-of-function-only reversal change the signs? (research log, round 34)

    python sign_basis.py annotate --url http://127.0.0.1:11600    # the model reads every signed statement again, blind to its sign
    python sign_basis.py score --reference omnipath.tsv           # code derives the signs and repeats the agreement tests

annotate asks for the state of the source gene and the change of the target. It never sees the earlier sign. score applies the rule.
"""
import argparse
import csv
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from build_causal_gene_network import EVIDENCE, aggregate, validate

ROOT = Path(__file__).resolve().parent.parent
IN, OUT = ROOT / "results" / "causal_pubmed", ROOT / "results" / "sign_basis"
STATES = ["normal_or_increased", "knockdown_loss_or_inhibition", "loss_of_function_mutation", "activating_mutation",
          "new_function_mutation", "mutation_function_not_stated", "unclear"]
MUT = STATES[2:6]
CHANGES = ["raised", "lowered", "no_change", "not_stated"]
# round 34 amendment: every statement whose sentence has a word for an altered gene is read, and 600 random others as a check of this list
WORDS = re.compile(r"muta|variant|polymorphi|\bSNPs?\b|missense|nonsense|truncat|frameshift|hot-?spot|gain[- ]of|loss[- ]of|activating|constitutive|"
                   r"oncogenic|dominant|wild|\bwt\b|\bmt\b|p53(?:mt|wt)|null|deficien|defect|delet|germline|somatic|allel|codon|fusion|rearrang|"
                   r"inactivat|alterat|altered|aberra|carrier|lesion|genotyp|substitut|insertion|\bdel\b|\b[A-Z]\d{2,4}(?:[A-Z*]|fs|del)|"
                   r"(?:Ser|Thr|Tyr|Lys|Arg|Cys|Gly|Val|Leu)[- ]?\d+[A-Z]", re.I)
N_OTHER = 600
PROMPT = """You read one sentence from an ovarian cancer paper. It says something about how the gene {s} (source) affects the gene {t} (target).
Answer two questions about that effect only.

1. source_state: which state of {s} does the sentence connect with the change of {t}?
- normal_or_increased: the normal gene or protein, its expression, activity, overexpression, ligand or treatment with the protein
- knockdown_loss_or_inhibition: knockdown, knockout, silencing, deletion, low expression, or inhibition by a drug; no mutation
- loss_of_function_mutation: a mutation that the sentence describes as loss of function (for example truncating, inactivating, deleterious,
  loss of the normal protein's activity), or whose stated effect is the loss of a named normal function of {s}
- activating_mutation: a mutation that the sentence describes as activating, oncogenic or constitutively active
- new_function_mutation: a mutant protein that the sentence says has gained a function that the normal protein does not have
- mutation_function_not_stated: a mutation, mutant or variant of {s}, but the sentence does not say what it does to the function of {s}
- unclear: none of these can be decided
Use only the words of the sentence. Do not decide from your knowledge of the gene. If {s} is mutated in the background but the sentence
changes {s} by knockdown, inhibition or overexpression, use the state of that change. If the sentence states both the effect of the
normal gene and the effect of a mutation, use normal_or_increased.

2. target_change: in that state of {s}, what happens to {t} (its expression, activity, phosphorylation, stability or signalling)?
raised, lowered, no_change or not_stated. Give the change as it happens in that state. Do not reverse it.

quote: copy the words of the sentence, at most 15, that show the state of {s}.

Sentence: {x}

Answer with one JSON object only: {{"source_state": "...", "target_change": "...", "quote": "..."}}"""


def signed():
    """The signed statements that lie on a co-mention link, in the order of the file."""
    s = pd.read_csv(IN / "causal_sentences.csv", dtype=str)
    e = pd.read_csv(IN / "causal_edges.csv")
    s = s[pd.MultiIndex.from_frame(s[["source", "target"]]).isin(list(zip(e.source, e.target)))].reset_index(names="row")
    return s, s[s.effect != "unsigned"]


def to_read(g):
    w = g.sentence.str.contains(WORDS)
    return pd.concat([g[w], g[~w].sample(N_OTHER, random_state=0)]).assign(word=lambda d: d.sentence.str.contains(WORDS))


def ask(url, r, tries=3):
    for k in range(tries):
        b = {"model": "q", "messages": [{"role": "user", "content": PROMPT.format(s=r.source, t=r.target, x=r.sentence)}], "seed": k,
             "temperature": 0 if k == 0 else 0.3, "max_tokens": 5000, "chat_template_kwargs": {"enable_thinking": True}}
        try:
            q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
            d = json.loads(re.search(r"\{.*\}", json.load(urllib.request.urlopen(q, timeout=1200))["choices"][0]["message"]["content"], re.S).group())
            if d["source_state"] in STATES and d["target_change"] in CHANGES:
                return d["source_state"], d["target_change"], str(d.get("quote", ""))
        except (OSError, ValueError, AttributeError, TypeError, KeyError):
            pass
    return "invalid", "not_stated", ""


def annotate(url, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    path, (_, s) = OUT / "statements.csv", signed()
    done = set(pd.read_csv(path).row) if path.exists() else set()
    s = to_read(s)
    s = s[~s.row.isin(done)].sample(frac=1, random_state=0)
    s = s.assign(cue=s.sentence.str.contains("mutat|mutant|variant", case=False)).sort_values("cue", ascending=False, kind="stable")   # order only
    with open(path, "a", newline="") as f, ThreadPoolExecutor(workers) as ex:
        w = csv.writer(f)
        if not done:
            w.writerow(["row", "source_state", "target_change", "quote"])
        jobs = {ex.submit(ask, url, r): r.row for r in s.itertuples()}
        for j in as_completed(jobs):
            w.writerow([jobs[j], *j.result()])
            f.flush()
    print("done", len(done) + len(s))


def derive(state, change, old, policy):
    """New effect of one statement. Only mutation statements change; the others keep the earlier sign."""
    if state not in MUT:
        return "unsigned" if policy == "drop unclear" and state in ("unclear", "invalid") else old
    if policy == "no mutation statements" or change in ("no_change", "not_stated") or state == "new_function_mutation":
        return "unsigned"
    if state == "mutation_function_not_stated" and policy != "function not stated reversed":
        return "unsigned"
    up = (change == "raised") == (state == "activating_mutation")
    return "activates" if up else "inhibits"


def benchmark(edges, ref_path, n=10000):
    """Sign agreement on the eligible edges, against always-activation and against shuffled signs (margins kept)."""
    ref = pd.read_csv(ref_path, sep="\t", dtype=str)
    t = lambda c: ref[c].str.lower() == "true"
    d = ref[t("consensus_direction")]
    P = lambda m: set(zip(d[m].source_genesymbol, d[m].target_genesymbol))
    st, ih = P(t("consensus_stimulation") & ~t("consensus_inhibition")), P(t("consensus_inhibition") & ~t("consensus_stimulation"))
    e = {(a, b): (g == "activates", (a, b) in st) for a, b, g in zip(edges.source, edges.target, edges.sign)
         if g in ("activates", "inhibits") and ((a, b) in st) != ((a, b) in ih)}
    x, y = np.array(list(e.values())).T
    rng = np.random.default_rng(0)
    sh = np.array([(rng.permutation(x) == y).mean() for _ in range(n)])
    po, pe = (x == y).mean(), x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return e, {"n": len(x), "agree": int((x == y).sum()), "fraction": po, "table [ours act/inh][reference act/inh]":
               [[int((x & y).sum()), int((x & ~y).sum())], [int((~x & y).sum()), int((~x & ~y).sum())]],
               "always_activates": y.mean(), "shuffled_mean": sh.mean(), "shuffled_p": (int((sh >= po).sum()) + 1) / (n + 1), "kappa": (po - pe) / (1 - pe)}


def score(ref):
    s, sg = signed()
    a = pd.read_csv(OUT / "statements.csv").set_index("row")
    want = to_read(sg)
    assert set(want.row) <= set(a.index), "annotation incomplete"
    s = s.join(a.loc[want.row], on="row").fillna({"source_state": "not read", "target_change": "not_stated"})
    links = {tuple(sorted((r.gene_a, r.gene_b))): int(r.articles) for r in
             pd.read_csv(ROOT / "survival/data/modules_pubmed/gene_modules_edges.csv").itertuples()}
    old = pd.read_csv(IN / "causal_edges.csv").set_index(["source", "target"]).sign
    g = s[s.effect != "unsigned"]
    m = g[g.source_state.isin(MUT)]
    res = {"signed_statements": len(g), "states": g.source_state.value_counts().to_dict(), "mutation_statements": len(m),
           "mutation_edges": m.groupby(["source", "target"]).ngroups, "signed_edges": int(old.isin(["activates", "inhibits"]).sum()),
           "read_with_word": int(want.word.sum()), "check_sample": {"read": N_OTHER, "mutation_found": int(m.row.isin(want.row[~want.word]).sum())},
           "mutation_by_source": m.source.value_counts().head(15).to_dict()}
    # reproducibility: the sign that the old rule (reverse every mutation, loss or knockdown) gives from the blind answer
    k = g[g.target_change.isin(["raised", "lowered"]) & ~g.source_state.isin(["unclear", "invalid", "not read"])]
    r = np.where((k.target_change == "raised") == (k.source_state == "normal_or_increased"), "activates", "inhibits")
    res["old_rule_from_blind_answer"] = {q: [int((r == k.effect)[i].sum()), int(i.sum())] for q, i in
                                         (("all", k.effect.notna()), ("mutation", k.source_state.isin(MUT)),
                                          ("knockdown", k.source_state == "knockdown_loss_or_inhibition"))}
    base, res["original"] = benchmark(old.rename("sign").reset_index(), ref)
    for p in ("loss-of-function only", "no mutation statements", "function not stated reversed", "drop unclear"):
        t = s.assign(new=[e if e == "unsigned" else derive(q, c, e, p) for q, c, e in zip(s.source_state, s.target_change, s.effect)])
        E = aggregate(t[["article", "source", "target", "new", "evidence", "sentence"]].itertuples(index=False, name=None), links)
        new = E.set_index(["source", "target"]).sign.reindex(old.index)
        e, b = benchmark(E, ref)
        both = [q for q in e if q in base]
        b |= {"statements_changed": int((t.new != t.effect).sum()), "edge_signs": new.value_counts().to_dict(),
              "edge_changes": {f"{x} -> {y}": int(n) for (x, y), n in pd.Series(list(zip(old, new)))[(old != new).to_numpy()].value_counts().items()},
              "in_both": {"n": len(both), "agree_before": sum(base[q][0] == base[q][1] for q in both), "agree_after": sum(e[q][0] == e[q][1] for q in both)},
              "direction": {q: v for q, v in validate(E, links, ref)["C2_direction"].items() if q in ("n", "agree")},
              "h22r_panel": len(set(sum(([x.source, x.target] for x in E[(E.sign == "activates") & (E.articles >= 6)].itertuples()), [])))}
        res[p] = b
        if p == "loss-of-function only":
            E.to_csv(OUT / "edges_lof_only.csv", index=False)
            t[t.source_state.isin(MUT)].drop(columns="row").to_csv(OUT / "mutation_statements.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    assert derive("loss_of_function_mutation", "raised", "activates", "loss-of-function only") == "inhibits"
    assert derive("activating_mutation", "raised", "inhibits", "loss-of-function only") == "activates"
    assert derive("mutation_function_not_stated", "raised", "inhibits", "loss-of-function only") == "unsigned"
    assert derive("mutation_function_not_stated", "raised", "activates", "function not stated reversed") == "inhibits"
    assert derive("knockdown_loss_or_inhibition", "raised", "inhibits", "no mutation statements") == "inhibits"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["annotate", "score"])
    ap.add_argument("--url", default="http://127.0.0.1:11600")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--reference", type=Path)
    a = ap.parse_args()
    annotate(a.url, a.workers) if a.step == "annotate" else score(a.reference)
