#!/usr/bin/env python3
"""Directed (cause -> effect) gene network from what the papers state, not from co-mention.

    python build_causal_gene_network.py --edges links.csv [--model openai:gpt-4.1-mini] [--reference omnipath.tsv]

A co-mention link says only that two genes appear in one sentence. This script reads every
sentence that names both genes of a link and asks an LLM whether the sentence states that one
gene changes the other (expression, activity, phosphorylation, stability ...). Correlation,
co-expression, joint lists and binding without a direction give no edge.
Input:  --edges CSV with gene_a, gene_b, articles (a co-mention network, for example
        build_gene_modules.py's *_edges.csv) and the Markdown articles in --md-dir.
Output (in --out):
    causal_sentences.csv   one row per stated effect: article, source, target, effect, evidence, sentence
    causal_edges.csv       one row per directed edge: counts by effect and evidence, consensus sign
    validation.json        with --reference: direction / sign agreement and enrichment tests
and --html (default ../nets/gene_causal_network.html): interactive directed network.
--reference takes an OmniPath interactions TSV (columns source_genesymbol, target_genesymbol,
consensus_direction, consensus_stimulation, consensus_inhibition), e.g. from
https://omnipathdb.org/interactions?genesymbols=yes&datasets=omnipath,collectri,kinaseextra
Note: "causal" here means stated by the papers. Text cannot prove a cause; many are cell-line results.
"""
import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from pyvis.network import Network
from react_gpt.text import GENE_SYMBOL_RE, split_units
from scipy.stats import binomtest, norm
from tqdm import tqdm

from ovc_common import CODE_DIR, MD_DIR, NETS_DIR, llm_client
from temporal_link_validation import article_year

EFFECTS = ["activates", "inhibits", "unsigned"]
EVIDENCE = ["experiment", "cited_or_background", "hypothesis"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["relations"], "properties": {
    "relations": {"type": "array", "items": {"type": "object", "additionalProperties": False,
        "required": ["source", "target", "effect", "evidence"], "properties": {
            "source": {"type": "string"}, "target": {"type": "string"},
            "effect": {"type": "string", "enum": EFFECTS},
            "evidence": {"type": "string", "enum": EVIDENCE}}}}}}

PROMPT = """You read one sentence from an ovarian cancer paper. Genes named in it: {genes}.
List every relation where the sentence STATES that one of these genes (source) changes another
of these genes (target): its expression, activity, phosphorylation, stability, localisation or
signalling. The direction must come from the sentence (e.g. "X activates Y", "Y is induced by X",
"knockdown of X reduced Y", "X-mediated degradation of Y", "X is a transcription factor of Y").
effect: activates (source raises target), inhibits (source lowers target), unsigned (direction
clear, sign not). evidence: experiment (this paper's own result, "we found/showed", knockdown,
overexpression), cited_or_background (known biology or another study), hypothesis (may, could,
we propose, is thought to).
The sign is the effect of the normal (working) source gene. When the sentence states what a
mutation, loss, deletion, knockdown or inhibition of the source does, reverse it: "loss of X
lowers Y" and "X mutation prevents Y" mean X activates Y; "knockdown of X raised Y" means
X inhibits Y.
A ligand that binds or acts on its receptor counts as a relation: the ligand activates the
receptor ("EGF binds EGFR and activates it", "SPP1 acts on CD44", "CCL2 acts upon CCR2").
Give NO relation for: correlation, co-expression, association, joint mutation or co-occurrence,
binding or interaction without a direction, both genes only in one list, both acting on a third
thing, a drug or inhibitor acting on a gene (that is not a gene acting on a gene), mutations
found together ("KRAS-mutant cases also had PIK3CA mutations" gives nothing), a pathway or axis
name alone ("the JAK2/STAT3 pathway", "IL6/JAK1/STAT3 signalling", "the CXCL12/CXCR4 axis") when
the sentence does not state that one gene acts on the other, and arrows or an order in a list,
table, test sequence or figure label ("EGFR → ALK → ROS → panel"). When unsure, give nothing.
Remember: a drug, antibody or treatment is never the source. "Gefitinib, an EGFR inhibitor,
activated STAT3" gives nothing; "knockdown of EGFR lowered STAT3" gives EGFR activates STAT3. Use the gene symbols exactly as listed. If none, return an empty list.

Sentence: {sentence}"""


# ponytail: a verb cue prefilter keeps the LLM run to hours on a laptop; it drops sentences
# with an unusual verb. Pass --all-sentences when a GPU server runs it.
CUE = re.compile(r"activat|inhibit|suppress|induc|up-?regulat|down-?regulat|phosphorylat|increas|decreas|"
                 r"reduc|enhanc|promot|repress|degrad|stabili[sz]|knock|silenc|overexpress|target|regulat|"
                 r"block|abolish|mediat|depend|requir|driv|trigger|attenuat|restor|loss of|deplet", re.I)
NOT_GENES = {"LPA"}   # round 16 spot check: LPA here is lysophosphatidic acid, not the gene; edges dropped after the answer
MIN_WORDS = 6   # round 16: shorter units are table or figure fragments (8 also cut real effects)
# Round 14: second cue set, from stems counted in the units the first set dropped.
CUE_WIDE = re.compile(
    r"transcri|promoter|chromatin|chip\b|luciferase|reporter|bind|ligand|recruit|sequester|"
    r"signal+ing|axis|cascade|feedback|cross-?talk|downstream|upstream|effector|substrate|"
    r"ubiquitin|acetylat|methylat|sumoylat|neddylat|glycosylat|cleav|proteasom|turnover|half-life|"
    r"stimulat|elevat|augment|potentiat|boost|amplif(?:y|ies|ied)|accumulat|rais|fuel|foster|spur|"
    r"diminish|impair|abrogat|ablat|disrupt|antagoni|counteract|dampen|alleviat|amelior|prevent|limit|"
    r"modulat|control|govern|orchestrat|affect|influenc|confer|contribut|facilitat|accelerat|favou?r|"
    r"protect|maintain|sustain|rescue|revers|compensat|mimic|phenocop|fail(?:s|ed)? to|no longer|"
    r"caus|result(?:s|ed)? in|lead(?:s|ing)? to|led to|give rise|via\b|secret|translocat|nuclear|export|"
    r"knock-?out|si-?rna|sh-?rna|crispr|lost|loss\b|delet(?:ion|ed|ing) of|mutant .{0,40}(?:fail|lack)", re.I)


def findings_texts(html_path):
    """(article title, text) of each finding embedded in a findings explorer page (index.html)."""
    h = html_path.read_text(encoding="utf-8")
    meta, _ = json.JSONDecoder().raw_decode(h[h.index("=", h.index("const ALL_NODE_META")) + 1:].lstrip())
    return [("finding: " + m["article_title"], f'{m["actionable"]} {m["evidence"]}')
            for m in meta if m.get("node_type") == "actionable"]


def candidate_units(texts, links, all_sentences):
    """(source, unit, genes) for each text unit that names both genes of a link.
    texts: [(source id, text)]; Markdown articles are split into sentences, findings stay whole."""
    genes = {g for p in links for g in p}
    out = []
    for src, text in texts:
        units = [text] if src.startswith("finding: ") else split_units(text)
        for s in units:
            s = " ".join(s.split())
            hit = sorted(set(GENE_SYMBOL_RE.findall(s)) & genes)
            # ponytail: fragments (table cells, figure labels) and PDF font garbage gave false edges
            if len(s.split()) < MIN_WORDS or "\ufffd" in s or s.startswith("|"):   # "|": table rows (patient tables)
                continue
            if (len(s) < 2500 and (all_sentences or CUE.search(s) or CUE_WIDE.search(s))
                    and any((a, b) in links for i, a in enumerate(hit) for b in hit[i + 1:])):
                out.append((src, s, hit))
    return out


def extract(client, model, cands, workers):
    failed = []
    def one(c):
        art, s, hit = c
        try:
            rels = client.ask(model, PROMPT.format(genes=", ".join(hit), sentence=s), "json", schema=SCHEMA)["relations"]
        except Exception as exc:   # one bad answer must not stop a long run; listed at the end
            failed.append((art, s, str(exc)[:200]))
            return []
        return [(art, r["source"], r["target"], r["effect"], r["evidence"], s) for r in rels
                if r["source"] in hit and r["target"] in hit and r["source"] != r["target"]]
    with ThreadPoolExecutor(workers) as ex:
        rows = [row for rows in tqdm(ex.map(one, cands), total=len(cands)) for row in rows]
    if failed:
        print(f"{len(failed)} units failed (no JSON after retries); first: {failed[0]}")
    return rows


def aggregate(rows, links, years=None):
    """Directed edges kept only where the pair is a co-mention link (so this is a sub-network).
    years: {article id: publication year}; gives first_year / last_year (empty when no article has one)."""
    years = years or {}
    d = defaultdict(lambda: {"articles": set(), "sentences": 0, **{k: 0 for k in EFFECTS + EVIDENCE}, "example": ""})
    for art, s, t, eff, ev, sent in rows:
        if tuple(sorted((s, t))) not in links:
            continue
        e = d[(s, t)]
        e["articles"].add(art); e["sentences"] += 1; e[eff] += 1; e[ev] += 1
        if ev == "experiment" or not e["example"]:
            e["example"] = sent
    out = []
    for (s, t), e in d.items():
        signed = e["activates"] + e["inhibits"]
        sign = ("unsigned" if not signed else "activates" if e["activates"] >= 2 / 3 * signed
                else "inhibits" if e["inhibits"] >= 2 / 3 * signed else "conflicting")
        ys = [years[a] for a in e["articles"] if years.get(a)]
        out.append({"source": s, "target": t, "sign": sign, "articles": len(e["articles"]),
                    "first_year": min(ys) if ys else None, "last_year": max(ys) if ys else None,
                    "sentences": e["sentences"], **{k: e[k] for k in EFFECTS + EVIDENCE},
                    "comention_articles": links[tuple(sorted((s, t)))], "example": e["example"]})
    if not out:
        raise SystemExit("No stated effects found; nothing to build.")
    df = pd.DataFrame(out).astype({"first_year": "Int64", "last_year": "Int64"})
    return df.sort_values(["articles", "sentences"], ascending=False)


def cmh_one_sided(tables):
    """Cochran-Mantel-Haenszel test, one-sided (odds ratio > 1). tables: [(a, b, c, d)] per stratum,
    a = exposed & outcome, b = exposed & no outcome, c = unexposed & outcome, d = unexposed & none."""
    num = var = 0.0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2:
            continue
        num += a - (a + b) * (a + c) / n
        var += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    z = num / math.sqrt(var) if var else 0.0
    return z, float(norm.sf(z))


def validate(edges, links, ref_path):
    ref = pd.read_csv(ref_path, sep="\t", dtype=str)
    truth = lambda col: ref[col].str.lower() == "true"
    directed = ref[truth("consensus_direction")]
    ref_dir = set(zip(directed.source_genesymbol, directed.target_genesymbol))
    ref_any = {tuple(sorted(p)) for p in zip(ref.source_genesymbol, ref.target_genesymbol)}
    pairs = lambda m: set(zip(directed[m].source_genesymbol, directed[m].target_genesymbol))
    stim = pairs(truth("consensus_stimulation") & ~truth("consensus_inhibition"))
    inh = pairs(truth("consensus_inhibition") & ~truth("consensus_stimulation"))

    # C2: direction, over edges whose pair has exactly one direction in the reference
    c2 = [(s, t) in ref_dir for s, t in zip(edges.source, edges.target) if ((s, t) in ref_dir) != ((t, s) in ref_dir)]
    # C3: sign, over signed edges whose ordered pair has one reference sign
    c3 = [(sg == "activates") == ((s, t) in stim) for s, t, sg in zip(edges.source, edges.target, edges.sign)
          if sg in ("activates", "inhibits") and ((s, t) in stim) != ((s, t) in inh)]
    # C4: co-mention links with a stated effect vs links without, in the reference, matched on article count
    causal = {tuple(sorted(p)) for p in zip(edges.source, edges.target)}
    lk = pd.DataFrame([(p, n) for p, n in links.items()], columns=["pair", "articles"])
    lk["causal"] = lk.pair.isin(causal); lk["in_ref"] = lk.pair.isin(ref_any)
    lk["stratum"] = pd.qcut(lk.articles.rank(method="first"), 5, labels=False)
    tables = [(int((g.causal & g.in_ref).sum()), int((g.causal & ~g.in_ref).sum()),
               int((~g.causal & g.in_ref).sum()), int((~g.causal & ~g.in_ref).sum())) for _, g in lk.groupby("stratum")]
    z, p4 = cmh_one_sided(tables)

    def binom(x):
        return {"n": len(x), "agree": sum(x), "fraction": round(sum(x) / len(x), 3) if x else None,
                "p": binomtest(sum(x), len(x), 0.5, alternative="greater").pvalue if x else None}
    res = {"C2_direction": binom(c2), "C3_sign": binom(c3),
           "C4_enrichment": {"causal_in_ref": f"{lk[lk.causal].in_ref.sum()}/{lk.causal.sum()}",
                             "other_in_ref": f"{lk[~lk.causal].in_ref.sum()}/{(~lk.causal).sum()}",
                             "strata": tables, "cmh_z": round(z, 2), "p": p4}}
    ps = sorted((v["p"], k) for k, v in res.items() if v["p"] is not None)
    for i, (p, k) in enumerate(ps):   # Holm
        res[k]["p_holm"] = min(1.0, max(ps[j][0] * (len(ps) - j) for j in range(i + 1)))
        res[k]["pass"] = res[k]["p_holm"] < 0.05
    edges["in_reference"] = [("same direction" if (s, t) in ref_dir else "reverse direction" if (t, s) in ref_dir
                              else "undirected" if tuple(sorted((s, t))) in ref_any else "no")
                             for s, t in zip(edges.source, edges.target)]
    return res


SEEDS = "TP53,BRCA1,BRCA2,PIK3CA,KRAS,ARID1A,CCNE1,MYC,NF1,RB1"   # the paper's seed genes (tier 0)


def tiers(links, seeds):
    """Tier of each gene = its distance from the nearest seed in the co-mention network (None: no path)."""
    adj = defaultdict(set)
    for a, b in links:
        adj[a].add(b); adj[b].add(a)
    dist, ring = {g: 0 for g in seeds if g in adj}, [g for g in seeds if g in adj]
    while ring:
        nxt = []
        for g in ring:
            for n in adj[g]:
                if n not in dist:
                    dist[n] = dist[g] + 1
                    nxt.append(n)
        ring = nxt
    return dist


def write_html(edges, path, title, tier=None, drug=None):
    color = {"activates": "#2b8a3e", "inhibits": "#c92a2a", "unsigned": "#868e96", "conflicting": "#e67700"}
    tier, drug = tier or {}, drug or {}
    tcol = ["#e8590c", "#f59f00", "#74b816", "#1c7ed6", "#7048e8"]   # T0 .. T4+; no path grey
    net = Network(height="900px", width="100%", directed=True, bgcolor="#ffffff", font_color="#222222",
                  cdn_resources="in_line", heading=title)
    net.barnes_hut(gravity=-5000, spring_length=150)
    out_deg, in_deg = Counter(edges.source), Counter(edges.target)
    for g in sorted(set(edges.source) | set(edges.target)):
        t, d = tier.get(g), drug.get(g)
        fill = "#adb5bd" if t is None else tcol[min(t, 4)]
        dtxt = ("" if not d else f"\nDRUGGABLE ({d['kind']}): {d['biomarkers']}"
                + (f"\nOvarian: {d['ovarian']}" if d["ovarian"] else "\nOvarian: no approved therapy in the table")
                + (f"\nApproved in: {d['cancers']}" if d["cancers"] else ""))
        net.add_node(g, label=g + (" Rx" if d else ""), size=8 + 3 * (out_deg[g] + in_deg[g]) ** 0.5,
                     tier=99 if t is None else t, drug=bool(d), borderWidth=4 if d else 1,
                     color={"background": fill, "border": "#000000" if d else fill},
                     shape="diamond" if t == 0 else "dot",
                     title=f"{g}\ntier {'none (no path to a seed)' if t is None else t}"
                           f"\nacts on {out_deg[g]} genes\nis acted on by {in_deg[g]} genes{dtxt}")
    for r in edges.itertuples():
        ref = f"\nCurated reference: {r.in_reference}" if "in_reference" in edges else ""
        yr = "" if pd.isna(r.first_year) else f"\nfirst stated {int(r.first_year)}, last {int(r.last_year)}"
        net.add_edge(r.source, r.target, color=color[r.sign], width=1 + 1.5 * math.log2(r.articles),
                     dashes=r.experiment == 0, year=None if pd.isna(r.first_year) else int(r.first_year),
                     title=(f"{r.source} {r.sign} {r.target}\n{r.articles} articles, {r.sentences} sentences "
                            f"(experiment {r.experiment}, cited {r.cited_or_background}, hypothesis {r.hypothesis})"
                            f"\nco-mentioned in {r.comention_articles} articles{ref}{yr}\n\n\"{r.example[:400]}\""))
    path.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(path))
    legend = ("<div style='font:14px sans-serif;margin:8px'>Arrow = the papers state that the source gene changes "
              "the target gene. <b style='color:#2b8a3e'>green</b> activates, <b style='color:#c92a2a'>red</b> inhibits, "
              "<b style='color:#868e96'>grey</b> sign not stated, <b style='color:#e67700'>orange</b> papers disagree. "
              "Solid = at least one experiment in the paper itself; dashed = cited or hypothesis only. "
              "Width = number of articles. Node colour = tier, the distance from the seed genes in the co-mention "
              "network: <b style='color:#e8590c'>T0 seeds (diamonds)</b>, <b style='color:#f59f00'>T1</b>, "
              "<b style='color:#74b816'>T2</b>, <b style='color:#1c7ed6'>T3</b>, <b style='color:#7048e8'>T4+</b>, "
              "<b style='color:#adb5bd'>no path</b>. Thick black outline and \"Rx\" = druggable "
              "(a therapy is selected by or acts on the gene; hover for the drugs). "
              "Hover an edge for an example sentence.</div>")
    ys = edges.first_year.dropna()
    lo, hi = (int(ys.min()), int(ys.max())) if len(ys) else (0, 0)
    ts = sorted({t for t in tier.values() if t is not None})
    topts = "".join(f"<option value='{t}'>T0 to T{t}</option>" for t in ts)
    # filters: an edge shows if it was first stated up to the chosen year (no year: always) and both genes are
    # within the chosen tier; a gene shows if one of its edges shows
    legend += (f"<div style='font:14px sans-serif;margin:8px'><label>Edges first stated up to <b id='yv'>{hi}</b>: "
               f"<input type='range' id='yr' min='{lo}' max='{hi}' value='{hi}' style='width:300px;"
               f"vertical-align:middle'></label> &nbsp; <label>Genes in tiers: <select id='tr'>"
               f"<option value='99'>all</option>{topts}</select></label> &nbsp; <label><input type='checkbox' id='dr'> "
               f"only edges with a druggable gene</label> &nbsp; <span id='yn'></span> "
               f"(edges from findings without a year always show)</div>"
               "<script>document.addEventListener('DOMContentLoaded',()=>{const r=document.getElementById('yr'),"
               "s=document.getElementById('tr'),c=document.getElementById('dr');function f(){const y=+r.value,k=+s.value;"
               "document.getElementById('yv').textContent=y;const t={},dg={};nodes.get().forEach(v=>{t[v.id]=v.tier;dg[v.id]=v.drug;});"
               "const on=new Set();let n=0;edges.update(edges.get().map(e=>{const h=(e.year!=null&&e.year>y)||"
               "t[e.from]>k||t[e.to]>k||(c.checked&&!dg[e.from]&&!dg[e.to]);if(!h){on.add(e.from);on.add(e.to);n++;}return {id:e.id,hidden:h};}));"
               "nodes.update(nodes.get().map(v=>({id:v.id,hidden:!on.has(v.id)})));"
               "document.getElementById('yn').textContent=n+' edges, '+on.size+' genes';}"
               "r.addEventListener('input',f);s.addEventListener('change',f);c.addEventListener('change',f);setTimeout(f,500);});</script>")
    html = path.read_text(encoding="utf-8")
    path.write_text(html.replace("<body>", "<body>\n" + legend, 1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edges", type=Path, required=True, help="co-mention links CSV: gene_a, gene_b, articles")
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--model", default="openai:gpt-4.1-mini", help="react-gpt model name")
    ap.add_argument("--findings-html", type=Path, help="also read the findings embedded in this explorer page, e.g. ../index.html")
    ap.add_argument("--all-sentences", action="store_true", help="skip the verb cue prefilter")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="only the first N sentences (a trial run)")
    ap.add_argument("--think", action="store_true", help="let the model reason before it answers (slower)")
    ap.add_argument("--num-predict", type=int, default=4096, help="output tokens per unit; thinking on a long sentence can need more")
    ap.add_argument("--num-ctx", type=int, default=32768, help="Ollama context; 8192 holds one sentence plus its reasoning")
    ap.add_argument("--shuffle", action="store_true", help="read the units in a fixed random order, so a partial run is a random sample")
    ap.add_argument("--uncued-only", action="store_true", help="only units that neither cue set matches (the rest after a cued run)")
    ap.add_argument("--shard", help="i/n: only units i, i+n, i+2n, ... (split one run over n machines; merge their caches)")
    ap.add_argument("--druggable", type=Path, default=CODE_DIR.parent / "results" / "druggable_genes.csv",
                    help="druggable_genes.py output; genes in it get a mark and their drugs (skipped if missing)")
    ap.add_argument("--seeds", default=SEEDS, help="tier-0 genes for the tier colours and filter")
    ap.add_argument("--reference", type=Path, help="OmniPath interactions TSV for the agreement tests")
    ap.add_argument("--out", type=Path, default=CODE_DIR.parent / "results" / "causal_network")
    ap.add_argument("--html", type=Path, default=NETS_DIR / "gene_causal_network.html")
    a = ap.parse_args()

    links = {tuple(sorted((r.gene_a, r.gene_b))): int(r.articles) for r in pd.read_csv(a.edges).itertuples()}
    texts = [(f.stem, f.read_text(encoding="utf-8", errors="ignore")) for f in sorted(a.md_dir.glob("*.md"))]
    if a.findings_html:
        texts += findings_texts(a.findings_html)
    cands = candidate_units(texts, links, a.all_sentences or a.uncued_only)
    if a.uncued_only:
        cands = [c for c in cands if not (CUE.search(c[1]) or CUE_WIDE.search(c[1]))]
    if a.shuffle:
        random.Random(0).shuffle(cands)
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        cands = cands[i::n]
    cands = cands[: a.limit]
    print(f"{len(links)} links, {len(cands)} text units name both genes of a link "
          f"({sum(c[0].startswith('finding: ') for c in cands)} from findings)")
    client = llm_client(CODE_DIR / "data" / "causal-llm-cache", think=a.think, num_ctx=a.num_ctx, num_predict=a.num_predict)
    rows = [r for r in extract(client, a.model, cands, a.workers) if r[1] not in NOT_GENES and r[2] not in NOT_GENES]

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "causal_sentences.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["article", "source", "target", "effect", "evidence", "sentence"])
        w.writerows(rows)
    years = {f.stem: article_year(f.read_text(encoding="utf-8", errors="ignore")) for f in sorted(a.md_dir.glob("*.md"))}
    edges = aggregate(rows, links, years)
    linked = len({tuple(sorted(p)) for p in zip(edges.source, edges.target)})
    print(f"{len(rows)} stated effects -> {len(edges)} directed edges on {linked} of {len(links)} links "
          f"({(edges.experiment > 0).sum()} with experiment evidence); {client.calls} LLM calls, {client.cache_hits} cached")
    if a.reference:
        res = validate(edges, links, a.reference)
        res["C1"] = {"links": len(links), "links_with_stated_effect": linked, "directed_edges": len(edges),
                     "edges_with_experiment": int((edges.experiment > 0).sum()), "signs": edges.sign.value_counts().to_dict()}
        (a.out / "validation.json").write_text(json.dumps(res, indent=2, default=str))
        print(json.dumps(res, indent=2, default=str))
    tier = tiers(links, a.seeds.split(","))
    edges["source_tier"] = edges.source.map(tier).astype("Int64")
    edges["target_tier"] = edges.target.map(tier).astype("Int64")
    drug = (pd.read_csv(a.druggable).fillna("").set_index("gene").to_dict("index") if a.druggable.exists() else {})
    edges["source_druggable"] = edges.source.isin(drug)
    edges["target_druggable"] = edges.target.isin(drug)
    edges.to_csv(a.out / "causal_edges.csv", index=False)
    write_html(edges, a.html, "Ovarian cancer gene network: stated cause and effect", tier, drug)
    print("wrote", a.out, a.html)


if __name__ == "__main__":
    main()
