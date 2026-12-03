# Handoff prompt: write the OVC literature-network paper

Give this prompt to the new researcher together with the HTML results page (also in the repository as `results/html/gene_network_modules.html`). The prompt is also in the repository as `paper/HANDOFF.md`.
https://nafiz43.github.io/OVC-Analysis/nets/gene_network_modules.html
(local copy: `OVC-Analysis/nets/gene_network_modules.html`; open the section "What the network is good for: tested hypotheses").

Status on 2026-12-02. All numbers below come from `OVC-Analysis/survival/data/research_log.md`. If a number here and the log do not agree, the log is correct. Tell Nafiz about the difference.

---

## 1. Your task

You are a researcher in biomedical informatics and computational pathology. Your job is to write the paper in LaTeX: a journal manuscript, ready for submission, from completed experiments on ovarian cancer (TCGA-OV). The experiments are done, and each test was written in a research log before it ran. Your work is to:

1. Read Nafiz's paper-writing skill (Section 8) before you write anything. Follow it for every section.
2. Read the HTML page, the research log and `results/README.md` in full before you write. All results are in the `results/` folder of the repository.
3. Write the manuscript in LaTeX in the `paper/` folder of the `OVC-Analysis` repository. Start from the template `paper/main.tex` and `paper/refs.bib`. Build it with `tectonic main.tex` (in `paper/`). Use the framing in Section 3. Do not use the framing of the old MICCAI draft.
4. Present the **OVC Gene Network Explorer** as a contribution of the paper: a public web tool. See Section 4b.
5. Keep both figures in the main paper: Fig. 1 (methodology) and Fig. 2 (the tier figure: seeds and rings T1 to T3). See Section 7.
6. Use only the numbers in the log. Do not run new experiments, and do not recompute numbers. If you think the paper needs an experiment, write it in a list for Nafiz (`open_items.md`, Section 10).
7. Give Nafiz the manuscript (LaTeX), a list of open problems, and a table that shows the source of each number.

## 2. The study in short

We mined 4,011 deduplicated cancer research articles (PDF to text, with no language model). Two genes are linked when 2 or more articles name both genes in one sentence. The link weight is the number of such articles. The network has 900 genes and 4,613 links. Ten classic ovarian cancer genes are the seeds (TP53, BRCA1, BRCA2, PIK3CA, KRAS, ARID1A and others; see the page). "Rings" T1 to T3 are the genes at network distance 1 to 3 from the seeds.

Then we asked: does this network hold real information? We used three independent checks:

- **Time:** does the network predict links that later papers report?
- **Tumour expression:** do the links agree with TCGA-OV mRNA, and do network genes carry subtype information?
- **Histology:** do H&E slides show network genes better than matched genes?

We also asked whether the network helps prognosis or a slide model. It does not. These negative results are part of the paper.

## 3. Framing (use this)

Working title, which you can change: *"Does a literature co-mention network capture tumour biology? Validation against time, tumour expression and histology in ovarian cancer."*

The central message: a simple co-mention network from papers is more than popularity. It predicts future literature links, its links agree with tumour co-expression, and H&E slides show its genes better than matched genes, also inside one subtype. But it does not improve prognosis, and it gives no gain as an auxiliary target for a slide model. Literature attention marks biology that histology can see, mostly tissue make-up, but it is not a prognostic tool.

Do **not** use the old framing, "literature modules as priors improve a slide model". That test (S3) failed.

Target venue: a journal for biomedical informatics or bioinformatics, for example *Journal of Biomedical Informatics*, *Bioinformatics* or *Briefings in Bioinformatics*. Ask Nafiz which one before you format the paper. MICCAI is a poor fit, because MICCAI expects an image method that gives better results.

## 4. Results you can use (all pre-registered unless marked)

Pass = p < 0.05 after the correction stated in the log. "Lead" = the idea came from an earlier result, so it is exploratory.

### 4.1 Literature over time
| ID | Test | Result |
|---|---|---|
| H1 | Network built up to 2022 predicts links after 2022, beyond gene popularity. Logistic regression, 5-fold CV; paired bootstrap over genes (2,000) | AUC 0.842 to 0.882; gain +0.0397 (95% CI +0.0115 to +0.0701), p = 0.0025. Gain positive at splits 2019 (+0.038), 2020 (+0.067), 2021 (+0.038), 2023 (+0.046), 2024 (+0.060). 124,487 candidate pairs, 305 new links |
| H4 | H1 with "named together once before" in both models | AUC 0.884 to 0.903; gain +0.0195 (CI +0.0024 to +0.0386), p = 0.0145. About half of H1 stays |
| H2 | Structure predicts STRING interactions (experiments and databases, score ≥ 0.4, no text mining) among unlinked pairs | AUC 0.646 to 0.655; gain +0.0097 (CI +0.0043 to +0.0155), p = 0.001. 4,263 of 124,487 pairs (3.4%) in STRING. Small effect |

Holm over H1 and H2: both pass.

### 4.2 Tumour expression
| ID | Test | Result |
|---|---|---|
| H5 | Mean \|r\| of linked genes vs 1,000 degree-preserving rewirings | 0.184 vs 0.117 (sd 0.0013, max 0.121), z = 53, p = 0.001. All pairs: 0.132. Link weight vs \|r\|: Spearman ρ = −0.089 |
| H6 | H5 without 292 same-family links | 0.169 vs 0.117, z = 42, p = 0.001 |
| H7 (lead) | 200 random 30-gene panels from rings T1 to T3 (625 genes) vs 200 random panels; ridge logistic with clinical covariates; macro AUC for 4 subtypes | 0.902 (IQR 0.887 to 0.916) vs 0.846, p = 6.6e-54. Clinical only: 0.580 |
| H7c (lead) | H7 without the 1,500 genes with the highest Kruskal-Wallis H for subtype | 140 of 625 ring genes (22%) are in that set, vs 8.6% of all eligible genes. Without them: 0.816 vs 0.793 (p = 3e-21), vs connectivity-matched 0.801 (p = 4.5e-13) |
| H7d (lead) | H7 vs panels matched on expression connectivity | 0.902 vs 0.869, p = 4.2e-30 (random 0.842 in this run) |

### 4.3 Histology (290 patients, one frozen-section H&E slide each, Phikon-v2 tile features, 5-fold stratified CV × 5 repeats)
| ID | Test | Result |
|---|---|---|
| S1 (gate) | Mean tile feature predicts subtype | Macro AUC 0.800 (95% CI 0.764 to 0.835) |
| S2 / S2b | Slides predict module scores better than random sets / co-expression-matched sets | Fail: median r 0.257 vs 0.282 (p = 0.81) / 0.423 (p = 1) |
| S3 | ABMIL with module scores as auxiliary targets beats random-set targets | Fail: none 0.807, literature 0.813, random 0.817, Reactome 0.820. Literature − random −0.0044 (CI −0.0124 to +0.0043), p = 0.84 |
| S4 (lead) | Per gene, out-of-fold r of slide → mRNA: 900 network genes vs 2,700 non-network genes | 0.217 vs 0.137, p = 5.3e-29. Weighted degree vs r: ρ = 0.033 (p = 0.16, fail) |
| S5 (lead) | S4 with nulls matched on connectivity | 0.217 vs 0.178, p = 2.7e-9 |
| S6 (lead, main slide test) | S4 with nulls matched on connectivity × subtype eta² | 0.217 vs 0.196, p = 7.1e-5. Inside a subtype (S6b, reported only): 0.081 vs 0.048, p = 3.8e-8 |

The gap falls with each control: 0.080 (S4), 0.039 (S5), 0.021 (S6). Holm × 3 over H7c, H7d and S6: all pass.

The 15 best-predicted network genes are all stromal or matrix-related (THBS2 r = 0.82, FAP 0.81, COL8A1, COL10A1, FN1, CTSK, VCAN, LUM and others; `survival/data/slides/s6_gene_r.csv`). The page shows four H&E examples with FAP heat maps. They can be a figure.

### 4.4 Prognosis (all fail)
- RQ1, a 21-gene tier panel for OS (n = 181): out-of-fold C-index 0.47 to 0.59. Older higher numbers (C 0.685, AUROC 0.765) were in-sample and are **invalid**. Never cite them.
- Tiers, modules and network-weighted models for OS (clinical model C = 0.622): best +0.004, q = 1.
- H3: literature panels vs 500 random panels for PFS, DSS, platinum and subtype. No configuration passed the gate. Subtype showed +0.082, but the random-ranking control also won.

## 4b. The explorer tool (frame the paper with it)

Link: https://nafiz43.github.io/OVC-Analysis/explorer/
Source: `explorer/index.html` in the repository (one HTML file, no server, no install).

The paper has two contributions: the validation study (Sections 3 and 4) and this tool. The tool lets a reader explore the gene co-mention network:
- the tier plate: the 10 seed genes (T0) in the centre and rings T1 to T3 around them (the same view as Fig. 2);
- a gene search: type a gene symbol (or the start of one) to select it in the plate, see its ring, module, metrics and strongest links, and filter the link table;
- a choice of 9 ranking metrics for the genes in each tier (in-strength, degree, betweenness, PageRank and others);
- a table of every gene in rings T0 to T3, a table of every link with its article count, and the gene modules with their checks against STRING, Reactome and co-expression.

What to write:
- Name the tool in the title or the abstract, and list it as a contribution at the end of the Introduction.
- Add a Methods subsection "Interactive explorer": what it shows, the data behind it, and how it is built (a static web page from the network files).
- Add a short Results paragraph with a use example. For example, search FAP or CD163 and describe what the reader sees (ring, links, module). Take every value that you report from the tool or the result files.
- Add a figure with a screenshot of the tool (supplement, or main paper if the journal allows a fifth figure).
- Give the link in the abstract and in "Data and code availability".
- Do not claim a user study, usage numbers or clinical use. The tool is for research and exploration only.
- If the journal has a software or application-note format (for example *Bioinformatics* Application Notes), tell Nafiz. A tool paper can be a better fit than a full article.

If you think the tool needs a change (a feature, a label, a bug), write it in `open_items.md`. Do not change `explorer/index.html` yourself.

## 5. Things you must not say

- Do not say the network "improves" a slide model or prognosis.
- Do not call H7, H7c, H7d, S4, S5 or S6 confirmed findings. They are leads from one cohort (TCGA-OV). Say that they need an external cohort.
- Do not say "variance-matched" for H7b or S4. The mRNA table is z-scored per gene (SD IQR 0.982 to 1.007), so that match was empty. Report H7b and S4 as "vs random genes", and use S5, S6, H7c and H7d as the controls.
- Do not say "first", "novel", "state of the art" or "significant" without a test and a comparator.
- Do not cite the in-sample RQ1 numbers.
- Slides are frozen sections, encoder Phikon-v2, tiles 224 px at about 0.5 µm/px, at most 4,000 tiles per slide. The old draft says UNI, 20x, 256 px and FFPE. That is wrong.

## 6. Weak points a reviewer will attack (address them in Limitations)

1. One cohort. External data is not done yet (CPTAC-OV for S6; GSE9891 for H7).
2. Small effects: S6 gap 0.021 in r; H2 gain +0.010.
3. Tissue make-up: the best-predicted genes are stromal. S6 controls subtype and connectivity, but not cell-type scores (for example ESTIMATE). This control is not done.
4. Repeated authors can link older and newer papers (H1). A split by author group is not done.
5. STRING's curated-database channel is partly built from the literature (H2).
6. Some publication years come from file names.
7. The absolute expression level is not controlled, because the table is z-scored.

## 7. Suggested structure

1. **Introduction.** Start from how cancer papers are written: genes are named together in sentences. A co-mention network is cheap and needs no language model. The gap: such networks are rarely tested against data that does not come from text. State the primary goal and three testable hypotheses (time, expression, histology). End with the scope of the contribution.
2. **Methods.** An overview and a workflow figure (Fig. 1). Then: corpus and deduplication; network, seeds and tiers (with the tier figure, Fig. 2, in the main paper); temporal validation; validation against expression (rewiring, rings, subtype); slides (data, tiling, encoder, per-gene prediction, matched nulls); prognosis tests; pre-registration and multiple-testing rules.
3. **Results.** In the same order as Methods. Put the negative results in their own subsection; do not hide them.
4. **Discussion.** One paragraph with the answer and the main numbers. Then a comparison with prior work (text-mining networks, HE2RNA-style expression prediction), the limitations in order, and a careful conclusion that names the next study.

Figures and tables:
- Fig. 1: workflow. **Done:** `paper/figures/methodology.pdf` (vector PDF, already in the template). The editable source is in Nafiz's Lucid document "[AngioVision] Paper Figures", page "OVC | Methodology"; the builder is `paper/figures/ovc_methodology.js`. To change the figure, ask Nafiz. Do not redraw it.
- Fig. 2 (**required in the main paper, not the supplement**): the tier figure. It shows the network as tiers: the 10 seed genes (T0) in the centre and rings T1, T2 and T3 around them, with the top-ranked genes of each ring. **Done:** `paper/figures/tiers_radial.pdf` (vector; SVG source `tiers_radial.svg`), already in the template in the Methods subsection "Corpus and co-mention network". It comes from the "The ranking decides which genes each tier keeps" section of the results page (default ranking: in-strength, light background). Refer to it in the text where you define the seeds and rings. Some gene labels overlap at the top and top right (CD27, CXCR3, CXCL13; CCNB1, TOP2A, CD44; ALK, BRAF). Ask Nafiz to fix them before submission, or remove those labels and name the genes in the caption.
- Fig. 3: H1 gain over the split years with CIs.
- Fig. 4: H5 real vs rewired distribution, and the H7, H7c and H7d panel AUC distributions.
- Fig. 5: S4, S5 and S6 r distributions (the gap falls), plus the H&E and FAP examples (`results/html/img/`).
- Table 1: all hypotheses, pass or fail (as on the page).
- Supplement: the full pre-registration log.

## 8. Writing rules: follow Nafiz's paper-writing skill

Follow Nafiz's paper-writing skill for all of the manuscript. It is the `nafiz-writing-skill` in his skills repository:
https://github.com/Nafiz43/nafiz-claude-skills/blob/main/skills/nafiz-writing-skill/SKILL.md

The repository is private. Ask Nafiz for read access. Read `SKILL.md` and its `references/graph.md` before you write. If you use Claude Code, install the skill and invoke it for each section. The skill covers his voice, how he builds one connected story (Introduction chain, purpose then hypothesis, Methods map, lean Discussion), the Methods/Results split, and how to keep claims at the strength of the evidence. The short list below is a reminder, not a replacement for the skill.

- Write in ASD-STE100 Simplified Technical English as far as the journal allows. Use a maximum of 25 words in a descriptive sentence and 6 sentences in a paragraph. Use the active voice and simple tenses, and do not use "-ing" verb forms. Technical names, numbers and citations do not change. Give Nafiz a list of the sentences that do not follow STE.
- Use plain and direct prose. Do not use em dashes, promotional words ("groundbreaking", "paves the way", "delve") or "Moreover/Additionally" as filler.
- Methods say what we did. Results give the numbers. Do not put measured numbers in Methods.
- Write the claims at the strength of the evidence. A lead is a lead.

## 9. Files and sources

- Results page: link at the top.
- Explorer tool: https://nafiz43.github.io/OVC-Analysis/explorer/ (source `explorer/index.html`).
- Repository: `OVC-Analysis` (GitHub, Nafiz43). Start with `results/`: it holds every result file, the research log and the HTML page (`results/html/`), with a `README.md` that maps each file to its hypothesis. The important files are:
  - `paper/main.tex`, `paper/refs.bib`, `paper/figures/methodology.pdf`, `paper/figures/tiers_radial.pdf`: the LaTeX template, the 13 checked references, Fig. 1 (methodology) and Fig. 2 (tiers). Write here.
  - `nets/img/he_*.jpg`: the H&E thumbnails and FAP heat maps (from `survival/slide_figures.py`).
  - `survival/data/research_log.md`: the pre-registrations and all results. This is the source of truth.
  - `code/temporal_link_validation.py` (H1, H2, H4); `code/validate_gene_modules.py` (H5, H6); `survival/ring_vs_random.py` (H7, H7c, H7d); `survival/experiments.py` (H3); `survival/slide_experiments.py` (S1 to S6); `survival/slide_features.py` (tiling and Phikon-v2); `survival/slide_figures.py` (H&E figures).
  - Result files: `survival/data/slides/*.csv`, `survival/data/ring_vs_random_subtype*.csv`, `survival/data/temporal_corpus4011/`, `survival/data/modules_corpus4011/`.
- Old MICCAI draft (`main.tex`): ask Nafiz for a copy. Do not put it in the public repository. You can reuse its Methods text for the corpus and the network, but correct the slide details (Section 5). Its 13 references were checked against Crossref and PMLR on 2026-12-01, and they are already in `paper/refs.bib`.
- References you must add, with each one checked against the primary source: Phikon-v2, CPTAC-OV and ESTIMATE (if they are cited), GSE9891 (Tothill 2008), and TCGA-OV slide access on GDC. Do not invent bibliographic fields.

## 10. What to give back

All files go in `paper/`, on a new branch with a pull request. Do not push to `main`.

1. `main.tex` and `refs.bib`, which build without errors with `tectonic main.tex` and have no `\tbd{}` left. When Nafiz picks the journal, move the text into that journal's LaTeX class.
2. `numbers_check.md`: each number in the manuscript, with its line in the research log or its result file.
3. `open_items.md`: the experiments that a reviewer will probably ask for, in priority order. Recommended order: ESTIMATE cell-type control for S6; CPTAC-OV replication of S6; GSE9891 replication of H7; author-group split for H1.
4. A short list of the claims that you were not sure about.

Ask Nafiz before you decide: the journal, the author list, and whether to wait for the external cohort before you submit.
