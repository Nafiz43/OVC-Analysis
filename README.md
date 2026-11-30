# OVC Analysis

Literature mining and survival analysis for high-grade serous ovarian cancer (HGSOC).

The project has two parts that share one gene vocabulary:

1. **Literature mining** (`code/`). About 1,000 ovarian cancer papers go from PDF to Markdown. An LLM then extracts findings, biomarkers and gene-linked recommendations, and the results become interactive network pages.
2. **Survival analysis** (`RQ1-Analysis/`). This part asks whether genes that the literature links to a seed gene set predict overall survival in TCGA-OV. Each gene panel is scored with an out-of-fold C-index and compared with random gene panels of the same size.

The general-purpose engines come from the **[react-gpt](https://github.com/Nafiz43/react-gpt-package)** package (the ReACT-GPT project, where these ideas started). They are the LLM client for Ollama, OpenAI and Anthropic, PDF reading, text cleanup, mention counts and the explorer page. This repo holds only what is specific to OVC: prompts, dictionaries, gene lists, the survival analysis and the page wiring. `requirements.txt` installs react-gpt straight from GitHub. See [What comes from react-gpt](#what-comes-from-react-gpt).

Published pages (GitHub Pages): <https://nafiz43.github.io/OVC-Analysis/>

| Page | What it shows | Made by |
|---|---|---|
| [`index.html`](https://nafiz43.github.io/OVC-Analysis/) | Searchable network of extracted findings and dictionary groups, with keyword and semantic search | `code/build_findings_explorer.py` |
| [`ovc_research_plan.html`](https://nafiz43.github.io/OVC-Analysis/ovc_research_plan.html) | Research plan v2 (hypotheses, matched nulls, validation) | static page, edited directly |
| [`ovarian_gene_impact_network.html`](https://nafiz43.github.io/OVC-Analysis/ovarian_gene_impact_network.html) | Gene impact network | static page (no generator script in the repo) |
| [`nets/actionable_gene_network.html`](https://nafiz43.github.io/OVC-Analysis/nets/actionable_gene_network.html) | Recommendation to gene network (65 good-prognosis genes) | `code/build_gene_recommendation_network.py` |
| `nets/articles_to_{genes,proteins,dna,rna,meth_rna}.html` | Article to entity networks | `code/build_entity_networks.py` |
| [`pilot_study.html`](https://nafiz43.github.io/OVC-Analysis/pilot_study.html), `pilot_study_net_graph.html` | Pilot study: article to topic graph | `Pilot_Study_Analysis.ipynb` |
| `OLDindex.html`, `nets/actionable_gene_net_updated.html`, `nets/actionable_dictionary_group_network.html` | Older versions, kept for reference | |

---

## Repository layout

```
OVC-Analysis/
├── requirements.txt              one environment for everything
├── code/                         literature mining
│   ├── ovc_common.py             OVC paths + glue to react-gpt (LLM client, PDF text)
│   ├── 00_pdf_preprocessor.py    PDFs -> numbered Markdown
│   ├── 01_article_analysis.py    findings + dictionary groups (local Qwen via Ollama)
│   ├── 02_gene_occurrence_finder.py   gene mention counts across the Markdown corpus
│   ├── 03_gene_eda.py            plots of the gene counts
│   ├── extract_entities.py       biomarkers / actionables / environment per article (OpenAI)
│   ├── article_findings_analysis.py   recommendations tied to a gene list (OpenAI)
│   ├── build_findings_explorer.py     -> index.html
│   ├── build_entity_networks.py       -> nets/articles_to_*.html
│   ├── build_gene_recommendation_network.py  -> nets/actionable_gene_network.html
│   ├── entity_stats.py           entity counts -> Excel
│   └── data/                     NOT in git (papers, Markdown, results, .env)
├── RQ1-Analysis/                 survival analysis
│   ├── survival_cv.py            shared: load omics, features, out-of-fold C-index
│   ├── build_tiers.py            literature co-mention graph -> gene tiers
│   ├── tier_null_test.py         tier panels vs random-gene null
│   ├── tier_variants.py          32 pre-declared ways to build tiers, one shared null
│   ├── check_training.py         sanity checks of the CV (permuted labels, planted signal ...)
│   ├── RQ1_metrics.ipynb         first RQ1 analysis (Cox, KM, SHAP, model benchmark)
│   └── data/                     result CSVs/JSON in git; TCGA tables NOT in git
├── Pilot_Study_Analysis.ipynb    pilot: word cloud + article/topic graph
├── nets/                         generated network pages
└── *.html, style5.css            published pages
```

## Setup

```bash
git clone https://github.com/Nafiz43/OVC-Analysis.git && cd OVC-Analysis
uv venv --python 3.12 && source .venv/bin/activate     # or: python3.12 -m venv .venv
uv pip install -r requirements.txt                       # or: pip install -r requirements.txt
```

Every script has `--help`, and every script finds its data from its own location, so you can run it from any folder.

**Models.** All LLM steps take `--model` in react-gpt form. A bare name (`qwen3:32b`) runs on Ollama, at `localhost:11434` or at `OLLAMA_HOST`. `openai:<model>` and `anthropic:<model>` use those APIs. Every reply is cached in an `llm-cache/` folder next to the outputs, so a rerun does not pay for the same call twice. Failed attempts are logged in `llm-cache/errors/`. Defaults point at `code/data/` and `RQ1-Analysis/data/`. To keep the literature data somewhere else, set `OVC_DATA_DIR=/path/to/data`.

### Data you must supply

The repo does not hold the raw data (paper copyright, size and the TCGA terms). Put it here:

| What | Where | Format |
|---|---|---|
| Paper PDFs | `code/data/papers/<any sub-folders>/*.pdf` | We used 5 topic folders: `AI`, `biomarkers`, `epidemiology ,prognosis, treatment`, `genomics, transcriptomics, proteomics`, `others` (1,017 PDFs) |
| API key (hosted models only) | `code/data/.env` | `OPENAI_API_KEY=sk-...` or `ANTHROPIC_API_KEY=...`. With no key set, react-gpt asks for one in the terminal and does not save it. |
| Ollama + model (local models only) | local install, or a server named in `OLLAMA_HOST` | `ollama pull qwen3:32b` (the default for `01_article_analysis.py`; it needs a large GPU) |
| Gene lists | `code/data/HGSOCDATA/top prognostic mrna biomarkers.csv`, `top 5000 mrna.csv` | CSV with a `gene` column |
| TCGA-OV mRNA + clinical | `RQ1-Analysis/data/mrna_ov_tcga.csv` | one row per patient: `PATIENT_ID`, one column per gene (z-scores), `OS_MONTHS`, `OS_STATUS` (1 = died) |
| TCGA-OV copy number | `RQ1-Analysis/data/cna_ov_tcga (1).csv` | `PATIENT_ID` + one column per gene |
| TCGA-OV mutations | `RQ1-Analysis/data/final_df_ov_tcga_mutations.csv` | first column = patient ID, one 0/1 column per gene |

The TCGA tables come from the TCGA ovarian serous cystadenocarcinoma study (cBioPortal `ov_tcga`), reshaped to patients by genes.

---

## Part 1: Literature mining (`code/`)

```mermaid
flowchart LR
  P[papers/*.pdf] --> A00[00_pdf_preprocessor] --> MD[actionable-articles-preprocessed/N.md]
  MD --> A01[01_article_analysis<br/>Qwen via Ollama] --> F[results/actionable_findings_extracted.csv] --> EX[build_findings_explorer] --> IDX[index.html]
  MD --> A02[02_gene_occurrence_finder] --> OCC[HGSOCDATA/gene_occurrences_*.csv] --> A03[03_gene_eda] --> FIG[eda_figures/*.png]
  MD --> BT[RQ1-Analysis/build_tiers]
  P --> EE[extract_entities --task biomarkers] --> BIO[results/biomarkers_extracted_entities.csv] --> NET[build_entity_networks] --> N1[nets/articles_to_*.html]
  BIO --> ST[entity_stats] --> XL[entity_counts_all.xlsx]
  P --> AF[article_findings_analysis] --> REC[actionable-results/actionable_recommendations_by_article.csv] --> GN[build_gene_recommendation_network] --> N2[nets/actionable_gene_network.html]
```

Run the steps from `code/` in this order. Each step reads the output of the step before it.

### 00. PDF to Markdown: `00_pdf_preprocessor.py`
```bash
python 00_pdf_preprocessor.py [--papers DIR] [--out DIR] [--no-skip] [--debug]
```
- Engine: `react_gpt.preprocess`. Finds PDFs in all sub-folders and writes `1.md, 2.md, ...` with stable numbers. `_index.json` maps each number to its PDF.
- Uses `pymupdf4llm`, which handles multi-column layout and tables. Then it cleans the text: it removes `(cid:N)` font garbage, page numbers, journal headers and footers, spaced-out running headers and false table rows. It also cuts the text at References, Acknowledgments, Funding and similar sections.
- Each file starts with a header: title (from metadata, else the largest-font line on page 1), publication year (from metadata, else the most frequent year in the first 50 lines) and the source file.
- It is incremental: files that are done are skipped. It skips encrypted or broken PDFs and logs them. Scanned PDFs go through OCR on macOS.

### 01. Findings + dictionary groups: `01_article_analysis.py`
```bash
python 01_article_analysis.py [--md_dir DIR] [--model qwen3:32b] [--max_retries 3] [--timeout_sec 1800] ...
```
- Sends each Markdown article to the model through the react-gpt client. The article is cut so that the instructions, the article and the reply fit in `--num_ctx` (default 40960 tokens, so about 91,000 characters), and never above `--max_chars_per_article` (120,000). Ollama would otherwise drop the start of the prompt, where the instructions are, without an error. If a reply reaches `--num_predict` (default 8192 tokens), the article is split in two and each half is extracted, down to quarters. A JSON schema constrains the reply to `{"findings": [...]}`. The default model is `qwen3:32b` on Ollama, with `--num_ctx 40960`.
- Extracts findings with evidence. It tags each finding with one of three controlled dictionaries: **A** Chemotherapy & Resistance, **B** Survival & Clinical Outcome, **C** Molecular Subtypes & Therapy. It also records which dictionary phrases matched. The phrase lists are in `DICTIONARY_GROUPS`, so edit them to change the vocabulary.
- A reply that breaks the schema is retried (`--max_retries`). A row is dropped when it has no finding, no evidence, no dictionary phrase, or a group that is not A, B or C.
- Outputs in `code/data/results/`: `actionable_findings_extracted.csv`, `articles_with_no_actionables.csv`, a progress log (so you can resume) and `actionable_extraction_stats.txt` (counts per group, year and phrase).

### 02. Gene mention counts: `02_gene_occurrence_finder.py`
```bash
python 02_gene_occurrence_finder.py                                # both default gene lists
python 02_gene_occurrence_finder.py --genes my_genes.csv --out my_counts.csv
```
- For each gene, counts its mentions in all Markdown articles. A match is case-sensitive, and no letter or digit can touch the symbol. Single-letter symbols are skipped.
- Output: `gene, occurrence`, from most to fewest mentions.
- Caution: some symbols are also common abbreviations. For example, `HGS` (247 mentions, the top gene) is mostly "high-grade serous". `build_tiers.py` has a `STOP` list for these.

### 03. Gene count plots: `03_gene_eda.py`
```bash
python 03_gene_eda.py [--theme dark|light]
```
Prints summary statistics and the top 5 and bottom 5 genes. It saves a histogram and a top-10 bar chart for each list to `HGSOCDATA/eda_figures/`.

### Entity extraction: `extract_entities.py`
```bash
python extract_entities.py --task biomarkers  [--papers DIR] [--model openai:gpt-5-nano] [--limit 5]
python extract_entities.py --task actionables
python extract_entities.py --task environment
```
- Reads each PDF with react-gpt (`read_pdf`), cuts the text at "References" and keeps the first 10,000 words (`--word-cap`). The model (default `openai:gpt-5-nano`) must answer with a strict JSON schema built from the task's keys.
- Each task has a different output. `biomarkers` gives Proteins, Genes, DNA, RNA and Meth-RNA. `actionables` gives actionable recommendations. `environment` gives environmental and lifestyle exposures.
- Writes `results/<task>_extracted_entities.csv` (one row per article, keyed by the path under `--papers`, so two PDFs with the same name in different folders are both processed). Each parsed reply goes to `results/raw/<task>/`. That file is written last and marks the PDF as done, and a rerun after a crash does not add duplicate rows.
- To add a task, add one entry (a prompt and its JSON keys) to `TASKS`.

### Gene-targeted recommendations: `article_findings_analysis.py`
```bash
python article_findings_analysis.py [--papers code/data/papers/biomarkers] [--genes-file genes.txt] [--model openai:gpt-4.1-mini]
```
- For each PDF, the model extracts actionable recommendations that name genes from a fixed list. The default list is 65 good-prognosis genes. With `--genes-file` you give your own list, one symbol per line.
- Gene names that are not in the list are removed. A recommendation with no list genes left is dropped.
- Outputs in `actionable-results/`: one JSON file per article, `actionable_recommendations_by_article.csv` and `article_actionable_recommendations_summary.csv`. The JSON file is written after the CSV rows and marks the article as done. A rerun skips finished articles and does not add duplicate rows.

### Network pages
```bash
python build_findings_explorer.py [--input_csv ...] [--output_html ...] [--skip-embed] [--workers 4]
python build_entity_networks.py   [--csv results/biomarkers_extracted_entities.csv] [--out ../nets]
python build_gene_recommendation_network.py [--csv actionable-results/actionable_recommendations_by_article.csv]
python entity_stats.py            [--csv results/biomarkers_extracted_entities.csv] [--case-insensitive]
```
- `build_findings_explorer.py` (engine: `react_gpt.explorer`) writes a single self-contained HTML page. It contains a vis-network graph of findings and dictionary groups, a keyword search, and a semantic search. The semantic search uses `all-MiniLM-L6-v2` embeddings stored in the page, and Transformers.js embeds the query in the browser. To publish the page, copy it to `../index.html`.
- `build_entity_networks.py` writes one PyVis page per entity type. Blue boxes are articles and green ellipses are entities.
- `build_gene_recommendation_network.py` makes a bipartite graph of recommendations (AR_n) and genes, as interactive HTML and a static PNG.
- `entity_stats.py` counts unique entities and total mentions per category and writes one Excel sheet per category.

---

## Part 2: Survival analysis (`RQ1-Analysis/`)

**Question (RQ1).** Do genes that the literature links to well-known HGSOC driver genes predict overall survival in TCGA-OV? Do genes closer to the seed genes carry more signal (T0 > T1 > T2)?

**Method.** All scripts use the same scoring in `survival_cv.py`:
- For a gene panel, there is one feature per gene per omic (mRNA, CNA, MUT). Features with zero variance are dropped and missing values become 0.
- The model is a ridge Cox model (scikit-survival). The penalty α is chosen from {1, 10, 100, 1000} by an inner 3-fold CV in each training fold.
- The score is the mean **out-of-fold C-index** over 5-fold CV × 5 repeats. Every panel uses the same folds.
- The **null** is random gene panels of the same size, built the same way. Null genes and real panel genes pass the same rule: present in mRNA and CNA, and no mRNA value above |10|. MUT is optional for both, so a gene with no recorded mutation adds no MUT feature. A panel gene that fails the rule is left out and reported. One-sided p = (#null ≥ real + 1) / (N + 1).

| Script | Does | Output |
|---|---|---|
| `build_tiers.py` | Builds a gene co-mention graph from the Markdown articles: there is an edge when two genes are in the same sentence or paragraph in ≥ 2 articles. Tier 0 = 10 seed genes. Tier k = the genes at graph distance k, ranked by link strength (10 per tier). Options: text unit, edge threshold, survival-text-only, seed set, random ranking. | prints tiers; `--save` writes `data/literature_tiers.json` |
| `tier_null_test.py` | Scores each tier and each cumulative tier set (T0+T1, ..., T0..Tk, for whatever tiers the JSON has) against the random-gene null | `data/rq1_tier_null_test[_lit]_<omics>.csv` |
| `tier_variants.py` | Runs a grid of 32 tier-building variants (2 units × 2 thresholds × 2 contexts × 2 seed sets × 2 rankings). Every tier is tested against one shared null of 10-gene panels. Also runs a gradient test (slope of C over tier index). Benjamini-Hochberg q-values are computed over the variants for the gradient, and over the distinct seed panels (2) for T0. | `data/tier_variants.json`, `data/tier_variants_results.csv` |
| `check_training.py` | Checks that the CV can find signal: permuted labels (should be ≈ 0.5), planted signal (should rise with effect size), penalty sweep, elastic net | prints |
| `RQ1_metrics.ipynb` | The first analysis of the original 21-gene panel: KM curves, Cox HRs, time-dependent AUC, SHAP, and an out-of-fold benchmark of tier combinations × 3 architectures | `data/rq1_tier_combinations_filled.csv`, `data/rq1_tier_architecture_benchmark.csv` |

```bash
cd RQ1-Analysis
python build_tiers.py                                          # look at the default tiers
python tier_null_test.py --n-null 500 --tiers data/literature_tiers.json --omics mRNA,CNA
python tier_null_test.py --n-null 500                          # original 21-gene panel, all 3 omics
python tier_variants.py 500                                    # 32-variant grid (caches the null in data/*.npz; reused only for the same gene pool and settings)
python check_training.py
```
Run time: with `--n-null 3` a run takes about 45 s on a laptop. With 500 null panels per size it takes much longer, because the scripts use all CPU cores (joblib).

The notebook runs on Colab (it mounts Drive) and also locally (it reads `data/`). To run it locally, start Jupyter from `RQ1-Analysis/`.

### Current results (committed CSVs)

The result is **null**. No tier panel beats random gene panels of the same size:

| Panel (literature tiers) | C (mRNA+CNA, n=299) | p vs null | C (mRNA+CNA+MUT, n=181) | p vs null |
|---|---|---|---|---|
| T0 | 0.554 | 0.13 | 0.544 | 0.38 |
| T1 | 0.512 | 0.62 | 0.543 | 0.39 |
| T2 | 0.532 | 0.33 | 0.588 | 0.054 |
| T3 | 0.532 | 0.34 | 0.535 | 0.50 |
| T0..T3 | 0.548 | 0.27 | 0.567 | 0.27 |

500 null panels per size. In the 32-variant grid, the smallest BH-corrected q is 0.62 for the tier gradient and 0.21 for T0.

When you read or extend these results, keep these points in mind:
- Report only out-of-fold numbers. The notebook's in-sample Cox C-index (0.685) and AUROC (~0.77) are fit and scored on the same patients, so they are not valid.
- Use the C-index. The AUROC, AUPRC and F1 columns in the notebook treat `OS_STATUS` as a plain binary label and ignore censoring.
- Compare every panel with a matched random-gene null, and not only with 0.5. Random panels score about 0.52 to 0.55.
- LLM extraction is not deterministic. A rerun will give slightly different findings.

---

## Do the same analysis on another topic

1. Put your PDFs in `code/data/papers/` and run `00_pdf_preprocessor.py`.
2. Change the vocabulary: the `DICTIONARY_GROUPS` dictionary in `01_article_analysis.py`, the `TASKS` prompts in `extract_entities.py` and `--genes-file` for `article_findings_analysis.py`.
3. Run the extractors, then the network builders.
4. For survival, put your cohort tables in `RQ1-Analysis/data/` in the format above. Then change `OMIC_FILES` in `survival_cv.py` and the seed genes `T0` in `build_tiers.py`.

## What comes from react-gpt

These ideas started in the ReACT-GPT research code. The OVC scripts were copies or extensions of it. Now each shared part lives once, in the package:

| OVC step | Came from (ReACT-GPT research repo) | Now imports from react-gpt |
|---|---|---|
| `00_pdf_preprocessor.py` | `00_preprocess_articles.py` (pymupdf4llm). OVC added the text cleanup | `react_gpt.preprocess.convert_folder`, `react_gpt.text.postprocess` |
| `01_article_analysis.py` | `01_run_llm.py` (Ollama extraction with a resume log) | `react_gpt.models.ModelClient.ask(..., "json", schema=...)` |
| `extract_entities.py`, `article_findings_analysis.py` | own OpenAI calls | `ModelClient` (any provider) + `react_gpt.corpus.read_pdf` + `react_gpt.text` |
| `02_gene_occurrence_finder.py` | n/a | `react_gpt.text.count_mentions` |
| `build_findings_explorer.py` | `08_gen_react_network.py` (baked embeddings + Transformers.js) | `react_gpt.explorer.build_explorer` |

These parts stay in OVC because they are specific to this project: the prompts and dictionary groups, the gene lists, the survival analysis in `RQ1-Analysis/`, and the PyVis pages (`build_entity_networks.py`, `build_gene_recommendation_network.py`, `entity_stats.py`).

react-gpt also has a full pipeline of its own: multi-model extraction, reconciliation, SOUND/PRECISE voting, categories, an optional judge and an offline report. It has a medical domain mode (`react-gpt run --domain medicine`). The OVC steps above use only its building blocks.

react-gpt is under a UC Davis noncommercial license, and it requires a citation. Its method is patent pending (UC Case No. 2025-425; U.S. Provisional Nos. 63/841,126 and 64/107,343), and the license grants no patent rights. OVC installs it as a dependency and does not copy its code. For any commercial use, contact the UC Davis Technology Transfer Office.

## Old script names

| Old | New |
|---|---|
| `article_info_extractor_biomarkers.py` / `_actionables.py` / `_env.py` | `extract_entities.py --task biomarkers` / `actionables` / `environment` |
| `02_gene_occurence_finder.py` (was a copy of `03_gene_eda.py` with a light theme) | `02_gene_occurrence_finder.py` (real counter) + `03_gene_eda.py --theme light` |
| `gen_net_graph_all.py` | `build_findings_explorer.py` |
| `gen_net_graph_actionable_recommendations_by_article.py` | `build_gene_recommendation_network.py` |
| `article_info_network_generator.py` | `build_entity_networks.py` |
| `article_info_stat_generator.py` | `entity_stats.py` |
