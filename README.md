# OVC Analysis

Literature mining and survival analysis for high-grade serous ovarian cancer (HGSOC).

The project has two parts that share one gene vocabulary:

1. **Literature mining** (`code/`). About 1,000 ovarian cancer papers go from PDF to Markdown. An LLM then extracts findings, biomarkers and gene-linked recommendations, and the results become interactive network pages.
2. **Survival panel testing** (`survival/`). Tools that score a gene panel for overall survival in TCGA-OV with an out-of-fold C-index, compare it with random gene panels of the same size, and build gene panels from literature co-mentions.

The general-purpose engines come from the **[react-gpt](https://github.com/Nafiz43/react-gpt-package)** package (the ReACT-GPT project, where these ideas started). They are the LLM client for Ollama, OpenAI and Anthropic, PDF reading, text cleanup, mention counts and the explorer page. This repo holds only what is specific to OVC: prompts, dictionaries, gene lists, the survival analysis and the page wiring. `requirements.txt` installs react-gpt straight from GitHub. See [What comes from react-gpt](#what-comes-from-react-gpt).

Published pages (GitHub Pages): <https://nafiz43.github.io/OVC-Analysis/>

> **Paper:** "Beyond popularity: a literature gene co-mention network anticipates new findings and mirrors tumour co-expression in ovarian cancer" lives in [Nafiz43/OVC-Paper](https://github.com/Nafiz43/OVC-Paper) (synced with Overleaf), not in this repository.

| Page | What it shows | Made by |
|---|---|---|
| [`explorer/index.html`](https://nafiz43.github.io/OVC-Analysis/explorer/) | **OVC Gene Network Explorer**: the gene co-mention network as tiers around the 10 seed genes, with gene search, 9 ranking metrics, gene and link tables, and modules | built from `nets/gene_network_modules.html` (network sections) plus a search box |
| [`index.html`](https://nafiz43.github.io/OVC-Analysis/) | Searchable network of extracted findings and dictionary groups, with keyword and semantic search | `code/build_findings_explorer.py` |
| [`ovarian_gene_impact_network.html`](https://nafiz43.github.io/OVC-Analysis/ovarian_gene_impact_network.html) | Gene impact network | static page (no generator script in the repo) |
| [`nets/actionable_gene_network.html`](https://nafiz43.github.io/OVC-Analysis/nets/actionable_gene_network.html) | Recommendation to gene network (65 good-prognosis genes) | `code/build_gene_recommendation_network.py` |
| `nets/articles_to_{genes,proteins,dna,rna,meth_rna}.html` | Article to entity networks | `code/build_entity_networks.py` |
| `nets/gene_comention_network.html` | Gene co-mention network (once you build and push it) | `code/build_gene_comention_network.py` |
| `nets/gene_causal_network.html` | Directed network: one gene acts on another, as the papers state it (LLM-read sentences, exploratory); tiers, year filter, druggable genes | `code/build_causal_gene_network.py` |
| `explorer/index.html` | Network explorer: choose the seed genes (paper drivers, most frequent, druggable or your own list); the co-mention tiers grow from them, and the causal network is drawn on the same rings | data: `code/build_explorer_data.py`, then `code/add_druggable_to_explorer.py` |
| `results/druggable_genes.csv` | Druggable genes: a biomarker-by-cancer therapy table mapped to gene symbols; marked in the explorer, the results page and the causal network | `code/druggable_genes.py --xlsx <table>`, then `code/add_druggable_to_explorer.py` |
| [`pilot_study.html`](https://nafiz43.github.io/OVC-Analysis/pilot_study.html), `pilot_study_net_graph.html` | Pilot study: article to topic graph | `Pilot_Study_Analysis.ipynb` |
| `OLDindex.html`, `nets/actionable_gene_net_updated.html`, `nets/actionable_dictionary_group_network.html` | Older versions, kept for reference | |

---

## Repository layout

Result files are not tracked. The scripts write them to `results/` and `survival/data/`. Only the research log and the input gene lists are in the repository.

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
│   ├── build_gene_comention_network.py       -> nets/gene_comention_network.html (no LLM)
│   ├── build_gene_tiers.py                   seed genes -> T1, T2, ... tiers from co-mentions (no LLM)
│   ├── build_gene_modules.py                 co-mention network -> gene modules + bootstrap stability (no LLM)
│   ├── validate_gene_modules.py              modules vs STRING, Reactome and co-expression, with random baselines
│   ├── temporal_link_validation.py           do links from older papers predict links in newer papers?
│   ├── entity_stats.py           entity counts -> Excel
│   └── data/                     NOT in git (papers, Markdown, results, .env)
├── survival/                     survival panel testing
│   ├── survival_cv.py            shared: load omics, features, out-of-fold C-index
│   ├── build_tiers.py            literature co-mention graph -> gene tiers
│   ├── tier_null_test.py         tier panels vs random-gene null
│   ├── tier_variants.py          32 pre-declared ways to build tiers, one shared null
│   ├── check_training.py         sanity checks of the CV (permuted labels, planted signal ...)
│   ├── panel_survival_metrics.ipynb   Cox, KM, SHAP, model benchmark
│   └── data/                     research log and gene tier lists in git; TCGA tables NOT in git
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

**Models.** All LLM steps take `--model` in react-gpt form. A bare name (`qwen3:32b`) runs on Ollama, at `localhost:11434` or at `OLLAMA_HOST`. `openai:<model>` and `anthropic:<model>` use those APIs. Every reply is cached in an `llm-cache/` folder next to the outputs, so a rerun does not pay for the same call twice. Failed attempts are logged in `llm-cache/errors/`. Defaults point at `code/data/` and `survival/data/`. To keep the literature data somewhere else, set `OVC_DATA_DIR=/path/to/data`.

### Data you must supply

The repo does not hold the raw data (paper copyright, size and the TCGA terms). Put it here:

| What | Where | Format |
|---|---|---|
| Paper PDFs | `code/data/papers/<any sub-folders>/*.pdf` | We used 5 topic folders: `AI`, `biomarkers`, `epidemiology ,prognosis, treatment`, `genomics, transcriptomics, proteomics`, `others` (1,017 PDFs) |
| API key (hosted models only) | `code/data/.env` | `OPENAI_API_KEY=sk-...` or `ANTHROPIC_API_KEY=...`. With no key set, react-gpt asks for one in the terminal and does not save it. |
| Ollama + model (local models only) | local install, or a server named in `OLLAMA_HOST` | `ollama pull qwen3:32b` (the default for `01_article_analysis.py`; it needs a large GPU) |
| Gene lists | `code/data/HGSOCDATA/top prognostic mrna biomarkers.csv`, `top 5000 mrna.csv` | CSV with a `gene` column |
| TCGA-OV mRNA + clinical | `survival/data/mrna_ov_tcga.csv` | one row per patient: `PATIENT_ID`, one column per gene (z-scores), `OS_MONTHS`, `OS_STATUS` (1 = died) |
| TCGA-OV copy number | `survival/data/cna_ov_tcga (1).csv` | `PATIENT_ID` + one column per gene |
| TCGA-OV mutations | `survival/data/final_df_ov_tcga_mutations.csv` | first column = patient ID, one 0/1 column per gene |
| TCGA-OV clinical covariates | `survival/data/clinical_ov_tcga.csv` | made by `python survival/get_clinical.py` (downloads the open-access TCGA clinical file from the NCI GDC): age, FIGO stage, grade, residual disease |

The TCGA tables come from the TCGA ovarian serous cystadenocarcinoma study (cBioPortal `ov_tcga`), reshaped to patients by genes.

---

## How To

### Generate gene networks from papers

Every network starts from the same two steps. Run all commands from `code/`.

**Step 1. Put the PDFs in place.** Copy them to `code/data/papers/`. Sub-folders are fine.

**Step 2. Convert them to Markdown.**
```bash
python 00_pdf_preprocessor.py          # -> code/data/actionable-articles-preprocessed/1.md, 2.md, ...
```

Then build the network you need. Each network is one interactive HTML file. Open it in any browser: drag nodes to move them, scroll to zoom, and hover a node or edge for details.

| Network | Nodes and edges | LLM needed? |
|---|---|---|
| [A. Gene co-mention](#a-gene-co-mention-network-no-llm) | gene ↔ gene, when two genes are named in the same sentence | No |
| [B. Article to gene (and protein, DNA, RNA)](#b-article-to-gene-network) | article → each gene it names | Yes |
| [C. Recommendation to gene](#c-recommendation-to-gene-network) | recommendation → the genes it targets | Yes |
| [D. Findings explorer](#d-findings-explorer) | finding → its dictionary group, with search | Yes |

**A gene list** is a CSV with a `gene` column, one symbol per row:
```
gene
TP53
BRCA1
KRAS
```

#### A. Gene co-mention network (no LLM)

```bash
python build_gene_comention_network.py --genes my_genes.csv
```
- Two genes get an edge when they are named in the same sentence in at least 2 articles (`--min-articles`). The edge weight is the number of such articles.
- `--unit paragraph` links genes in the same paragraph, which gives more edges.
- `--context "surviv|prognos|hazard ratio"` counts only sentences that match the regex. Use it for a topic-specific network.
- `--max-edges 1500` sets how many of the strongest edges the page draws. The CSV keeps all edges.
- `--name` sets the output file names, so you can keep several networks.
- Outputs in `nets/`: `gene_comention_network.html`, `..._edges.csv` (gene_a, gene_b, articles) and `..._nodes.csv` (gene, articles, degree). You can open the CSVs in Cytoscape or Gephi.
- About 5 seconds for 1,000 articles and 5,000 genes. Symbols that are mostly abbreviations in papers (HGS, CAT, SET, ...) and one-letter symbols are skipped.

#### B. Article to gene network

```bash
python extract_entities.py --task biomarkers --model openai:gpt-5-nano      # or a local model: --model qwen3:32b
python build_entity_networks.py
```
- The model reads each PDF and lists the genes, proteins, DNA, RNA and methylated RNA it names.
- Outputs in `nets/`: `articles_to_genes.html`, plus `articles_to_proteins.html`, `articles_to_dna.html`, `articles_to_rna.html` and `articles_to_meth_rna.html`. Blue boxes are articles and green ellipses are entities.
- `python entity_stats.py` counts the entities and writes an Excel file with one sheet per type.

#### C. Recommendation to gene network

```bash
python article_findings_analysis.py --papers data/papers/biomarkers --genes-file my_genes.txt
python build_gene_recommendation_network.py
```
- `my_genes.txt` has one symbol per line. Without it, the script uses the built-in list of 65 genes.
- The model extracts concrete recommendations (for example, targeting or monitoring a gene) that name genes from the list. Genes that are not in the list are removed.
- Outputs in `code/data/actionable-results/`: `actionable_gene_network.html` (hover a red node to read the recommendation) and `actionable_gene_network.png`.

#### D. Findings explorer

```bash
python 01_article_analysis.py --model qwen3:32b          # or openai:gpt-5-nano
python build_findings_explorer.py
```
- The model extracts findings with their evidence, and tags each finding with a dictionary group. To change the groups, edit `DICTIONARY_GROUPS` in `01_article_analysis.py`.
- Output: `nets/actionable_dictionary_group_network.html`, with keyword search and semantic search. `--skip-embed` gives keyword search only and runs much faster.

#### Publish a network

Copy the HTML file into `nets/` (most scripts already write it there), commit it and push. GitHub Pages then serves it at `https://nafiz43.github.io/OVC-Analysis/nets/<file>.html`.

### Get gene tiers from papers

Gene tiers rank genes by how close they are to a set of seed genes in the co-mention network (section A above). T0 is the seeds, T1 is the genes linked directly to them, T2 is the genes one more step away, and so on. No LLM is needed, and no cohort data either.

```bash
python build_gene_tiers.py --genes my_genes.csv --seeds TP53,BRCA1,BRCA2
```
- Two genes are linked when they are named in the same sentence in at least 2 articles (`--min-articles`). `--unit paragraph` gives more links.
- Each tier is a full distance ring of the network, which can hold hundreds of genes. The tier keeps only the `--per-tier` (default 10) **most important** genes of that ring, ranked by `--rank`. The co-mention network has no direction, but the tiers give it one: "in" means links to the tier before (toward the seeds), and "out" means links to the tier after.

  | `--rank` | A gene ranks high when it ... |
  |---|---|
  | `strength` (default) | is linked to the tier before by many articles |
  | `in-degree` | links to many different genes of the tier before |
  | `out-degree` | links to many genes of the tier after (it leads further out) |
  | `out-strength` | is linked to the tier after by many articles |
  | `degree`, `weighted-degree` | has many links in the whole network (a hub) |
  | `betweenness` | lies on many shortest paths between other genes (a bridge between gene groups) |
  | `pagerank`, `eigenvector` | is linked to genes that are themselves well linked |
  | `random` | is drawn at random (a control) |
- `<name>_centrality.csv` lists **every** gene of the rings T0 to T`depth`, with all the metrics above, `within_degree` (links inside its own ring) and the tier it was kept in. Use it to choose your own cut-off, or to compare rankings. Betweenness uses a fixed sample of 500 genes when the network has more than 1,000 genes. Eigenvector centrality is computed on the largest connected part of the network, and genes outside it get 0.
- `--depth` sets the number of tiers after T0 (default 3). Building stops early when the next ring has too few genes, and the script says so.
- Choose the seeds (T0) in one of three ways:

  | Option | Seeds |
  |---|---|
  | `--seeds TP53,BRCA1,BRCA2` | A fixed list that you give |
  | `--top-seeds 10` | The 10 genes named in the most parsed articles. With `--context`, only matching text counts. `--auto-seeds` is the old name. |
  | `--random-seeds 10 --rng-seed 1` | 10 genes drawn at random from the genes that have at least one link, so tiers can grow from them. The same `--rng-seed` gives the same seeds. Run several `--rng-seed` values to get a random baseline for comparison. |
- `--context "surviv|prognos"` counts only text that matches the regex, both for the links and for `--top-seeds`.
- `--exclude HRD,CRS,DSS` skips symbols that are clinical abbreviations in papers. Check the seeds and tiers for these when the gene list is broad.
- Outputs in `code/data/HGSOCDATA/` (`--out`, `--name`): `gene_tiers.json` (`{"T0": [...], "T1": [...]}`), `gene_tiers.csv` (the kept genes with all metrics) and `gene_tiers_centrality.csv` (all genes of the rings).

**How far the tiers can grow.** Growth stops at `--depth`, or earlier when the next ring has fewer than `--per-tier` genes. The size of the rings depends mostly on `--min-articles` and `--unit`. For example, with 10 seeds and about 1,000 articles, sentence links in ≥ 2 articles gave rings of 104, 110, 87, 58, 25 and 6 genes, so 10 genes per tier is possible up to T5. A higher `--min-articles`, a `--context` filter or a shorter gene list makes the network smaller. `--unit paragraph` makes it larger.

To test the tiers for survival, pass the JSON to `survival/tier_null_test.py --tiers` (see Part 2).

### Find gene modules and validate them

A gene module is a group of genes that the papers discuss together: genes with more and stronger co-mention links inside the group than to the rest of the network. Modules come from the same co-mention network as section A (links need `--min-articles` articles; the link weight is the number of articles). No LLM is needed.

```bash
python build_gene_modules.py --genes my_genes.csv --bootstrap 100
python validate_gene_modules.py --modules data/HGSOCDATA/gene_modules.json --expr my_expression.csv
```
- **Modules.** Louvain community detection on the weighted network. `--resolution` above 1 gives more, smaller modules; below 1 gives fewer, larger ones. Modules with fewer than `--min-size` (3) genes are not reported. `--unit`, `--min-articles`, `--context` and `--exclude` work as for the tiers.
- **Stability.** The articles are resampled with replacement `--bootstrap` times and the modules are built again each time. `stability` is the mean best Jaccard overlap of a module with the resampled modules; a module is `stable` at 0.5 or more (`--stable`). `membership` (per gene) is how often the gene stays in the matching module.
- **Outputs:** `gene_modules.json`, `gene_modules_modules.csv` (size, links inside, top genes, stability), `gene_modules_genes.csv` (module and membership per gene), `gene_modules_edges.csv` (the network, with the number of articles per link).
- **Validation.** Each test has a random baseline:

  | Test | Question | Random baseline |
  |---|---|---|
  | STRING links | Do the co-mention links match known interactions? The share of links that STRING has from experiments or curated databases (score ≥ 0.4). STRING text mining is left out, because it is also built from co-mention. | Degree-preserving rewirings of the network (`--rewire`) |
  | Reactome | Does a module match a known pathway? Hypergeometric test against each Reactome pathway of 5 to 500 genes, network genes as background, BH inside the module. | Random gene sets of the same size (`--random`) |
  | Co-expression (`--expr`) | Do the module genes move together in tumours? Mean Pearson r over all gene pairs. | Random sets of the same size and the same literature frequency (weighted-degree quintiles) |

  Reactome and co-expression p values get BH correction over modules. The output is `gene_modules_validation.csv`. Only gene symbols are sent to STRING, and the Reactome gene sets are downloaded once and cached.
- Check the modules for symbols that are not genes in the text. For example, codons such as GCA or AGA are gene symbols too; drop them with `--exclude`.
- Modules made of one gene family (for example MCM2 to MCM5) pass the tests easily, because papers list family members together and they are co-regulated. Give more weight to larger modules that pass.

### Test whether older papers predict newer links

```bash
python temporal_link_validation.py --genes my_genes.csv --split-year 2022
```
The network is built only from the articles published up to `--split-year`. Each gene pair that is not linked there is a candidate, and it is a "new link" when later articles name both genes in one sentence in at least `--min-articles` articles. Each score ranks the candidates, and the script reports ROC AUC, average precision and precision of the top 100. Structure scores (common neighbours, Adamic-Adar, resource allocation) are compared with popularity baselines (degree product, product of the article counts of the two genes), and a cross-validated logistic model tells whether structure adds to popularity. The publication year comes from the Markdown header or from the source file name; articles without a year are left out.

### Reuse the pipeline on another topic

See [Do the same analysis on another topic](#do-the-same-analysis-on-another-topic).

---

## Part 1: Literature mining (`code/`)

```mermaid
flowchart LR
  P[papers/*.pdf] --> A00[00_pdf_preprocessor] --> MD[actionable-articles-preprocessed/N.md]
  MD --> A01[01_article_analysis<br/>Qwen via Ollama] --> F[results/actionable_findings_extracted.csv] --> EX[build_findings_explorer] --> IDX[index.html]
  MD --> A02[02_gene_occurrence_finder] --> OCC[HGSOCDATA/gene_occurrences_*.csv] --> A03[03_gene_eda] --> FIG[eda_figures/*.png]
  MD --> CM[build_gene_comention_network] --> N3[nets/gene_comention_network.html]
  MD --> BT[survival/build_tiers]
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
- It is incremental: files that are done are skipped. It skips encrypted or broken PDFs and logs them. Scanned PDFs go through OCR on macOS. `--workers 8` converts in parallel.
- **No duplicates reach the analysis.** Identical PDFs (same SHA-256) are skipped before conversion. After conversion, articles with the same DOI (read from the first two pages), the same title of 5+ words (unless their DOIs differ), or near-identical text (Jaccard ≥ 0.85 on 8-word shingles) are moved to `actionable-articles-preprocessed/_duplicates/`. `_duplicates.csv` lists each duplicate, the article it duplicates and why. The first-indexed copy is kept, and every analysis script reads only the main folder.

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
python build_gene_comention_network.py [--genes my_genes.csv] [--unit sentence|paragraph] [--min-articles 2] [--context REGEX]
```
- `build_gene_comention_network.py` (engine: `react_gpt.text.co_mentions`) links two genes named in the same sentence or paragraph in enough articles. It needs no LLM. See [How To, part A](#a-gene-co-mention-network-no-llm).
- `build_gene_tiers.py` turns that network into tiers around seed genes. See [Get gene tiers](#get-gene-tiers-from-papers).
- `build_findings_explorer.py` (engine: `react_gpt.explorer`) writes a single self-contained HTML page. It contains a vis-network graph of findings and dictionary groups, a keyword search, and a semantic search. The semantic search uses `all-MiniLM-L6-v2` embeddings stored in the page, and Transformers.js embeds the query in the browser. To publish the page, copy it to `../index.html`.
- `build_entity_networks.py` writes one PyVis page per entity type. Blue boxes are articles and green ellipses are entities.
- `build_gene_recommendation_network.py` makes a bipartite graph of recommendations (AR_n) and genes, as interactive HTML and a static PNG.
- `entity_stats.py` counts unique entities and total mentions per category and writes one Excel sheet per category.

---

## Part 2: Survival panel testing (`survival/`)

Tools that score any gene panel for overall survival, build gene panels (tiers) from the literature, and compare each panel with random gene panels of the same size.

**Scoring.** All scripts use `survival_cv.py`:
- For a gene panel, there is one feature per gene per omic (mRNA, CNA, MUT). Features with zero variance are dropped and missing values become 0.
- The model is a ridge Cox model (scikit-survival). The penalty α is chosen from {1, 10, 100, 1000} by an inner 3-fold CV in each training fold.
- The score is the mean **out-of-fold C-index** over 5-fold CV × 5 repeats. Every panel uses the same folds.
- **Clinical baseline** (`--clinical`): age, stage, grade and residual disease go into every model, real and random. The output then has a "clinical only" row and each panel's gain over it (`dC_vs_clinical`), and p tells whether a panel adds more to the clinical model than random genes do. Missing clinical values are filled with the training-fold median. Published clinical-only models for ovarian cancer reach a C-index of about 0.62, and gene signatures validated on other datasets reach about 0.56 to 0.60 ([Yuan et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4102885); [Waldron et al. 2014](https://pubmed.ncbi.nlm.nih.gov/24700801/)).
- **Other outcomes** (`--target`, in `experiments.py`, `weighted_network_model.py` and `module_survival.py`): `os` (default), `pfs` (progression-free survival) and `dss` (disease-specific survival) are scored by the C-index with the same Cox models; `platinum` (resistant vs sensitive) and `subtype` (TCGA mRNA subtype: differentiated, immunoreactive, mesenchymal, proliferative) are scored by ROC AUC (macro one-vs-rest for subtype) with ridge logistic regression. The "C" column of each report then holds that score. Run `python get_targets.py` once to download them (`data/targets_ov_tcga.csv`, not in git). Only patients with a known value are used, so the patient count changes with the target (platinum: about 150).
- The **null** is random gene panels of the same size, built the same way. Null genes and real panel genes pass the same rule: present in mRNA and CNA, and no mRNA value above |10|. MUT is optional for both, so a gene with no recorded mutation adds no MUT feature. A panel gene that fails the rule is left out and reported. One-sided p = (#null ≥ real + 1) / (N + 1).

| Script | Does | Output |
|---|---|---|
| `build_tiers.py` | Gene tiers from `code/build_gene_tiers.py` (see [Get gene tiers](#get-gene-tiers-from-papers)), with the candidate genes taken from the omics tables. Default: 10 seeds, sentence links in ≥ 2 articles, 10 genes per tier, T1 to T3. The co-mention network is cached per setting, so the 32-variant grid builds in about 10 s. | prints tiers; `--save` writes `data/literature_tiers.json` |
| `tier_null_test.py` | Scores each tier and each cumulative tier set (T0+T1, ..., T0..Tk) against the random-gene null | `data/tier_null_test[_lit]_<omics>.csv` |
| `tier_variants.py` | Runs a grid of 32 tier-building variants (2 units × 2 thresholds × 2 contexts × 2 seed sets × 2 rankings). Every tier is tested against one shared null of 10-gene panels, plus a gradient test (slope of C over tier index). Benjamini-Hochberg q-values are computed over the variants for the gradient, and over the distinct seed panels for T0. | `data/tier_variants.json`, `data/tier_variants_results.csv` |
| `experiments.py` | Gated experiment runner over `experiment_plan.json`: Level 1 compares ranking families (proximity, hubs, bridges, random control), and later levels run only on what passed the gate before (gain over random panels, q, repeats, gain over the clinical model) | `data/experiments/level<N>.{csv,md}` |
| `weighted_network_model.py` | One elastic-net Cox model on all network genes, where a network metric sets how strongly each gene is shrunk; compared with equal shrinkage and with random weightings | `data/weighted_network_model.csv` |
| `get_targets.py` | Downloads other outcomes: PFS and DSS (cBioPortal PanCancer Atlas), platinum status (cBioPortal ov_tcga_pub) and the TCGA mRNA subtype (GDC PanCanAtlas) | `data/targets_ov_tcga.csv` |
| `module_survival.py` | Scores each gene module (from `code/build_gene_modules.py`) as one feature, the mean z-scored mRNA of its genes, on top of the clinical covariates, against random gene sets of the same size | `<modules>_survival.csv` (`_<target>.csv` for other targets) |
| `get_clinical.py` | Downloads TCGA-OV clinical covariates: age, FIGO stage (IA = 1.0 to IV = 4.0), grade (1 to 4) and residual disease (0 none, 1 = 1-10 mm, 2 = 11-20 mm, 3 = >20 mm) | `data/clinical_ov_tcga.csv` |
| `check_training.py` | Checks that the CV can find signal: permuted labels (should be ≈ 0.5), planted signal (should rise with effect size), penalty sweep, elastic net | prints |
| `panel_survival_metrics.ipynb` | Kaplan-Meier curves, Cox hazard ratios, time-dependent AUC, SHAP, and an out-of-fold benchmark of panel combinations × 3 model types | `data/tier_combinations_filled.csv`, `data/tier_architecture_benchmark.csv` |

```bash
cd survival
python build_tiers.py                                          # look at the default tiers
python tier_null_test.py --n-null 500 --tiers data/literature_tiers.json --omics mRNA,CNA
python tier_null_test.py --n-null 500                          # the built-in example panel, all 3 omics
python get_clinical.py                                         # once: clinical covariates
python tier_null_test.py --n-null 500 --tiers data/literature_tiers.json --omics mRNA,CNA --clinical
python tier_variants.py 500                                    # 32-variant grid (caches the null in data/*.npz; reused only for the same gene pool and settings)
python check_training.py
```
Run time: with `--n-null 3` a run takes about 45 s on a laptop. With 500 null panels per size it takes much longer, because the scripts use all CPU cores (joblib).

The notebook runs on Colab (it mounts Drive) and also locally (it reads `data/`). To run it locally, start Jupyter from `survival/`.

**Good practice for these tools**
- Report only out-of-fold numbers. A model that is fit and scored on the same patients gives an optimistic C-index.
- Use the C-index. AUROC, AUPRC and F1 on `OS_STATUS` treat it as a plain binary label and ignore censoring.
- Compare every panel with a matched random-gene null, and not only with 0.5. Random panels often score above 0.5.
- LLM extraction is not deterministic. A rerun will give slightly different findings.

---

## Do the same analysis on another topic

1. Put your PDFs in `code/data/papers/` and run `00_pdf_preprocessor.py`.
2. Change the vocabulary: the `DICTIONARY_GROUPS` dictionary in `01_article_analysis.py`, the `TASKS` prompts in `extract_entities.py` and `--genes-file` for `article_findings_analysis.py`.
3. Run the extractors, then the network builders.
4. For survival, put your cohort tables in `survival/data/` in the format above. Then change `OMIC_FILES` in `survival_cv.py` and the seed genes `T0` in `build_tiers.py`.

## What comes from react-gpt

These ideas started in the ReACT-GPT research code. The OVC scripts were copies or extensions of it. Now each shared part lives once, in the package:

| OVC step | Came from (ReACT-GPT research repo) | Now imports from react-gpt |
|---|---|---|
| `00_pdf_preprocessor.py` | `00_preprocess_articles.py` (pymupdf4llm). OVC added the text cleanup | `react_gpt.preprocess.convert_folder`, `react_gpt.text.postprocess` |
| `01_article_analysis.py` | `01_run_llm.py` (Ollama extraction with a resume log) | `react_gpt.models.ModelClient.ask(..., "json", schema=...)` |
| `extract_entities.py`, `article_findings_analysis.py` | own OpenAI calls | `ModelClient` (any provider) + `react_gpt.corpus.read_pdf` + `react_gpt.text` |
| `02_gene_occurrence_finder.py` | n/a | `react_gpt.text.count_mentions` |
| `build_gene_comention_network.py`, `build_gene_tiers.py` | n/a | `react_gpt.text.co_mentions`, `AMBIGUOUS_SYMBOLS` |
| `build_findings_explorer.py` | `08_gen_react_network.py` (baked embeddings + Transformers.js) | `react_gpt.explorer.build_explorer` |

These parts stay in OVC because they are specific to this project: the prompts and dictionary groups, the gene lists, the survival tools in `survival/`, and the PyVis pages (`build_entity_networks.py`, `build_gene_recommendation_network.py`, `entity_stats.py`).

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
