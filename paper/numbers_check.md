# Manuscript number audit

The source of truth is the [research log](../survival/data/research_log.md). Line numbers refer to that file at [17b41b8](https://github.com/Nafiz43/OVC-Analysis/blob/17b41b8ccae3cb180555d8c268c7e4c0585ed88e/survival/data/research_log.md). The ledger covers the abstract, text, hypothesis table and figures. The same source applies to repeated values. Reported precision follows the research log unless the linked source provides a design setting or supporting record.

| Location and test | Numbers in the manuscript | Source |
| --- | --- | --- |
| Corpus and graph | 4,011 articles, 3,902 dated, 900 genes, 4,613 links, at least 2 distinct articles per edge | Log lines 13–14, 52–58 |
| Corpus configuration and workflow figure | MinHash Jaccard cutoff 0.85, 10 seed genes, distances 1–3 | [Handoff](HANDOFF.md) lines 23 and 111, [workflow source](figures/ovc_methodology.js), [seed and graph code](../survival/build_tiers.py#L24) |
| Tier figure and explorer | Ring sizes 255, 243 and 127. FAP in T2, module M6, with 10 links. ACTA2–FAP had support from three articles. Supplementary Fig. S1 shows the same selected record. | [Explorer data](https://github.com/Nafiz43/OVC-Analysis/blob/ffb6742304f09cfc6b4254310b423c6bd1ec7997/explorer/index.html#L155), [module edges](../results/expression_and_subtype/modules_corpus4011/gene_modules_edges.csv), [supplied tier figure](figures/tiers_radial.pdf) |
| H1 setup and primary result | 2022 cutoff, 5 folds, 2,000 gene resamples, AUC 0.842 and 0.882, gain 0.0397, 95% CI 0.0115–0.0701, P=.0025 | Log lines 16–21, 31–34 |
| H1 alternate cutoffs and Figure 3 | 1,000 gene resamples per cutoff. 2019 +0.038, 2020 +0.067, 2021 +0.038, 2023 +0.046, 2024 +0.060 | Log lines 22, 33–35. Only the primary confidence interval is recorded. |
| H2 | STRING threshold 0.4, 4,263/124,487 (3.4%), AUC 0.646 and 0.655, gain 0.0097, 95% CI 0.0043–0.0155, P=.001 | Log lines 23–25, 36–40 |
| H4 | AUC 0.884 and 0.903, gain 0.0195, 95% CI 0.0024–0.0386, P=.0145 | Log lines 42–48 |
| H5 and Figure 4A | 1,000 rewirings, 5 swaps per edge, observed 0.184, null 0.117, null SD 0.0013 and maximum 0.121, all pairs 0.132, P=.001, Spearman −0.089 | Log lines 52–59 |
| H6 and Figure 4A | 292 observed edges removed by 3-character prefix rule, 0.169 and 0.117, P=.001 | Log lines 60–64 |
| H7 and H7b | 200 panels per arm, 30 genes, 625 ring genes, 0.902 (IQR 0.887–0.916) vs 0.846 (0.820–0.865), P=6.6e−54, secondary random arm 0.852, P=6.5e−48, clinical-only 0.580 | Log lines 75–88, 169–172. Clinical baseline corroborated in [H7d output](../survival/data/round8_h7d.log#L4). |
| H7c and Figure 4C | Exclusion of 1,500 genes, 140/625 ring genes (22%) vs 8.6% overall, 0.816 vs 0.793 (P=3e−21) and 0.801 (P=4.5e−13) | Log lines 173–177 and 198–205, [run output](../survival/data/round8_h7c.log), [saved panel scores](../survival/data/ring_vs_random_subtype_excl1500.csv) |
| H7d and Figure 4B | 2,000 reference genes, quintiles, 0.902 vs 0.842 (random) and 0.869 (connectivity match), P=4.2e−30 for matched comparison | Log lines 178–180 and 198–205, [run output](../survival/data/round8_h7d.log), [saved panel scores](../survival/data/ring_vs_random_subtype.csv) |
| Slide design | 290 patients, one slide per patient, subtype breakdown 78/76/69/67, 224 pixels, about 0.5 μm/pixel, at most 4,000 tiles, 5 folds and 5 repeats | Log lines 97–102 |
| S1 | Gate at 0.50, macro AUC 0.800, 95% CI 0.764–0.835 | Log lines 103–104 and 150–151 |
| S2 and S2b | Minimum 3 genes, 20 null sets per module, 5,000 draws for matching, module r 0.257, controls 0.282 (P=.81) and 0.423 (P=1) | Log lines 105–113, 152–154 |
| S3 | AUC 0.807 (no task), 0.813 (literature), 0.817 (random), 0.820 (Reactome), literature minus random −0.0044 (95% CI −0.0124 to 0.0043), P=.84. Literature minus no task +0.0063, P=.074. | Log lines 114–120 and 155–158, [paired comparisons](../survival/data/slides/s3_comparisons.csv) |
| S4, S4b and S4c | 900 vs 2,700 genes, median r 0.217 vs 0.137, gap 0.080, P=5.3e−29. Weighted degree ρ=0.033, P=.16; SD-adjusted ρ=0.030, P=.18. SD IQR 0.982–1.007. | Log lines 124–138, 161–163, 169–172, [saved gene scores](../survival/data/slides/s4_gene_r.csv) |
| S5, S5b and S6 | Median r 0.217 vs 0.178 and 0.196, gaps 0.039 and 0.021, P=2.7e−9 and 7.1e−5. Median connectivity 0.105 and 0.094. | Log lines 144–148, 159–166, 181–195 and 205, [S5 scores](../survival/data/slides/s5_gene_r.csv), [S6 scores](../survival/data/slides/s6_gene_r.csv) |
| S6b and Figure 5 | Subtype-centred medians 0.081 and 0.048. Four example slides, one per subtype. | Log lines 186–197, [saved scores](../survival/data/slides/s6_gene_r.csv), [figure selection script](../survival/slide_figures.py), [existing results page](../nets/gene_network_modules.html) |
| H3 | 500 null panels per target, best platinum gain 0.012 (q=.56), subtype PageRank gain 0.082, random ranking gain 0.067 | Log lines 26–29 and 66–73 |
| Earlier overall-survival tests | Clinical C-index 0.622, largest module increment +0.004, q=1 | Log lines 6–8 and 93–95 support the overall null. Values are recorded in the [clinical-only run](../survival/data/experiments_corpus4011/level1.md#L3) and [M37 row](../survival/data/modules_corpus4011/gene_modules_survival.csv#L38). |
| Boxplots | Quartiles and conventional 1.5-IQR whiskers | Plotting convention applied to saved panel and gene prediction scores. [Figure script](figures/plot_results.py). No models were rerun. |

Phikon-v2 and GSE9891 are model and dataset identifiers. The workflow figure is the supplied design artifact, which also contains the corpus and slide counts recorded above.
