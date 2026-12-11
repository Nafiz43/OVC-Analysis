# Results

All result files of the OVC literature-network study in one place (snapshot 2026-12-02). These are copies. The scripts write to `survival/data/`, and a new run updates those files, not these copies. `research_log.md` is the source of truth for every number: each hypothesis, its decision rule (written before the run) and its result.

| Folder / file | Tests | Made by |
|---|---|---|
| `research_log.md` | All rounds (1 to 8) | written by hand before and after each run |
| `html/gene_network_modules.html` | Results page: summary table, each hypothesis in depth, H&E examples, tier figure, modules. Open in a browser; images are in `html/img/` | built by hand from the log; live copy at https://nafiz43.github.io/OVC-Analysis/nets/gene_network_modules.html |
| `literature_over_time/` | H1, H2, H4: one CSV per split year (2019 to 2024, plus 2022 strict) | `code/temporal_link_validation.py` |
| `literature_over_time/temporal_links_tiers_split*.csv`, `temporal_tier_pairs_split2022.csv`, `temporal_tiers_split2022.png`, `temporal_seed_controls_split2022.*`, `temporal_time_to_discovery_split*.*`, `temporal_seed_compare*` | H8, H8b, H8c; H9 (seed controls, `--seed-controls 100`); H10 (time to discovery, `--time-to-discovery`); H11 (tiers vs all paths, `--seed-compare 20`, figure from `code/plot_seed_compare.py`): tiers (distance from the seeds) and new links | `code/temporal_link_validation.py --seeds ...` |
| `causal_network/causal_vs_comention_links.{csv,png}` | H15 to H20 (H18 printed only): causal (stated-effect) vs co-mention network features, both together, causal edges merged into the co-mention graph, and per-gene sociotechnical features (JSS 2026), for new co-mention and new causal links, splits 2020 to 2025 | `code/causal_vs_comention_links.py --genes genes.csv` |
| `expression_and_subtype/modules_corpus4011/` | H5, H6 (`gene_modules_validation.csv`), network edges, modules, module tests per outcome | `code/build_gene_modules.py`, `code/validate_gene_modules.py`, `survival/module_survival.py` |
| `expression_and_subtype/ring_vs_random_subtype*.csv`, `round8_h7*.log` | H7, H7b, H7d (full pools); H7c (`_excl1500`) | `survival/ring_vs_random.py` |
| `slides/` | S1 (`s1_oof.csv`), S2/S2b (`s2_module_r.csv`), S3 (`s3_*.csv`), S4 (`s4_gene_r.csv`), S5 (`s5_gene_r.csv`), S6/S6b (`s6_gene_r.csv`); run logs `round5` to `round8` | `survival/slide_experiments.py` |
| `prognosis/` | H3 and the overall-survival tests: `experiments*/` (Level 1 per outcome), tiers (`tier_*`, `literature_tiers.json`), weighted network model | `survival/experiments.py`, `survival/build_tiers.py`, `survival/tier_null_test.py`, `survival/tier_variants.py`, `survival/weighted_network_model.py` |
| `server_runs/` | Logs from the GPU server runs (Level 1, targets, weighted model), the 276-patient slide preview (`data/slides_n276_preview/`, not counted) and `tier_null_test_lit_clin_mRNA-CNA.csv` | same scripts, run on the lab server |
| `semmeddb/round27/semmeddb_round27{,_tests}.csv`, `run.log` | H25, H26, H26b (round 27): our co-mention structure vs PubMed-wide popularity and SemMedDB structure for new SemMedDB links and effects, cutoffs 2016 to 2022 | `code/semmeddb_extract.py`, then `code/semmeddb_baseline.py --genes genes.csv --semmed-dir DIR` |

Not included: the TCGA-OV input tables (`mrna`, `cna`, `mutations`, `clinical`, `targets`; get them with `survival/get_clinical.py` and `survival/get_targets.py` or from cBioPortal), the article PDFs (copyright) and the cached random-panel draws (`nulls/*.npz`, which the scripts make again).

Never cite the in-sample RQ1 numbers (C 0.685, AUROC 0.765). Under cross-validation, RQ1 is null.
