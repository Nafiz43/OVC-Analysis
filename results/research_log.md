# Research log

Each hypothesis is written here with its test and decision rule BEFORE it is run. Results are
added after, pass or fail. Family-wise rule: the hypotheses in one round are Holm-corrected.

## Earlier results (before this log)
- Literature gene panels (tiers, modules, network-weighted model) do not add to the clinical
  model for overall survival (corpus 1,004 and 4,011). All null.
- Prediction over time, exploratory (one split each, no test): popularity + structure AUC 0.882
  vs popularity 0.842 (split 2022); 0.896 vs 0.850 (split 2023).

## Round 1 (written 2026-12-01, before running)
Setup: code/temporal_link_validation.py, TCGA mRNA+CNA gene vocabulary minus codons, sentence
links in >= 2 articles, corpus 4,011 (3,902 with a year).

- **H1 (primary).** Network structure predicts future literature links beyond gene popularity.
  Test: split 2022; AUC(popularity + structure, 5-fold CV logistic) minus AUC(popularity, same
  model); paired bootstrap over GENES (pairs share genes, so a pair bootstrap would be too narrow):
  resample genes with replacement, weight each pair by the product of its genes' counts; 2,000
  resamples. (Amended before running: first draft said bootstrap over pairs.) Pass: one-sided p < 0.05 and
  95% CI of the difference above 0.
  Robustness (reported, not tested): the same difference at splits 2019, 2020, 2021, 2023, 2024.
- **H2.** Among gene pairs not linked in the older network, structure predicts known interactions
  (STRING experiments or databases, score >= 0.4, no text mining) beyond popularity.
  Test: same models and bootstrap, label = pair in STRING. Pass: as H1.
- **H3.** Literature gene panels beat random gene panels for at least one non-OS outcome
  (PFS, DSS, platinum, subtype). Test: experiments.py Level 1 per target (500 null panels,
  Holm over 3 families inside a target), then Holm over the 4 targets. Pass: any configuration
  passes the plan's gate after both corrections. (Running on sugaree.)

### Round 1 results (H1, H2; H3 still running)
- H1 PASS. Split 2022: AUC popularity 0.842 -> popularity + structure 0.882; gain +0.0397
  (95% CI +0.0115 to +0.0701), p = 0.0025. Robustness (gene bootstrap, 1,000): 2019 +0.038
  (p 0.001), 2020 +0.067 (0.001), 2021 +0.038 (0.001), 2023 +0.046 (0.011), 2024 +0.060 (0.025).
  The gain is positive at every split.
- H2 PASS (small effect). 4,263 of 124,487 unlinked pairs (3.4%) are STRING interactions.
  AUC popularity 0.646 -> + structure 0.655; gain +0.0097 (95% CI +0.0043 to +0.0155), p = 0.001.
  Caveat: the STRING "databases" channel holds curated pathways, which are partly built from
  the literature (but not from co-mention text mining).
- Holm over H1, H2 (worst case x3): p 0.0075 and 0.003, both pass.

## Round 2 (written before running)
- **H4.** The H1 gain is not only "the pair was already named together once". Test: as H1 (split
  2022, gene bootstrap 2,000), but both models also get the pair's number of older co-mention
  articles (0 or 1; pairs with >= 2 are linked and not candidates). Pass: p < 0.05.
- H4 PASS (half the effect). With the older co-mention count in both models: AUC 0.884 ->
  0.903, gain +0.0195 (95% CI +0.0024 to +0.0386), p = 0.0145. Structure still adds beyond
  "named together once before".
- H3 partial: PFS Level 1, 0 of 3 families pass.

## Round 3 (written before running)
- **H5.** Co-mention links match tumour co-expression beyond what gene degree explains.
  Data: TCGA-OV mRNA, network of corpus 4,011 (900 genes, sentence links in >= 2 articles).
  Statistic: mean |Pearson r| over the network's links. Null: 1,000 degree-preserving rewirings
  (double edge swaps, 5 x links each). Pass: empirical one-sided p < 0.05.
  Secondary (reported): Spearman rho between link weight (articles) and |r| over the links.
- H5 PASS. Mean |r| on 4,613 links 0.184 vs rewired 0.117 (sd 0.0013, max 0.121), z = 53,
  p = 0.001 (all pairs: 0.132). Secondary: link weight vs |r| Spearman rho = -0.089: the most
  co-mentioned pairs are not the most co-expressed.
- **H6 (robustness of H5, written before running).** Gene families (same symbol stem, e.g.
  COL1A1-COL1A2, MCM2-MCM4) are listed together and co-expressed. Repeat H5 with every link whose
  two symbols share the first 3 characters removed (from the real and the rewired networks).
  Pass: p < 0.05.
- H6 PASS. Without the 292 same-family links: mean |r| 0.169 vs rewired 0.117, z = 42, p = 0.001.
  Now built into code/validate_gene_modules.py (whole-network co-expression test).
- H3 FAIL. Level 1, 500 null panels per target, plan gate:
  PFS 0/3 (best betweenness +0.010, q 0.71); DSS 0/3 (all below random); platinum 0/3 (best
  betweenness +0.012, q 0.56); subtype 0/3: hubs (PageRank) +0.082 over random genes (q 0.006)
  and bridges +0.067 (q 0.016), but the random-ranking control also beat random genes (+0.067,
  p 0.008), so the gate flags the level and nothing passes.
  Secondary (not pre-registered): module scores vs random sets: 0/41 for PFS, DSS, platinum;
  5/41 for subtype (M2 immune: AUC 0.791 vs random 0.627, q 0.04). Weighted model: no metric
  beats uniform penalties by more than 0.012 for any target.

## Round 4 (written before running; suggested by the H3 subtype control, so exploratory)
- **H7.** Genes near the seeds (distance rings T1-T3, any ranking) predict TCGA subtype better
  than random genes. Test: 200 random 30-gene panels drawn from the eligible genes of rings
  T1-T3 vs 200 random 30-gene panels from all eligible genes; same CV (ridge logistic, clinical
  unpenalized, macro AUC). Pass: Mann-Whitney one-sided p < 0.05.
- **H7b.** H7 holds against random panels matched on mRNA standard deviation (same mix of SD
  deciles as each ring panel), because well-studied genes may simply vary more. Pass: as H7.
  Because H7 came from looking at the data, a pass is a lead for an independent cohort, not a finding.
- H7 PASS (exploratory). 625 eligible ring genes. Median macro AUC: ring panels 0.902
  (IQR 0.887-0.916) vs random 0.846 (0.820-0.865), Mann-Whitney p = 6.6e-54.
- H7b PASS (exploratory). vs SD-matched random 0.852 (0.827-0.873), p = 6.5e-48.
  Caveats: the TCGA subtypes were defined by clustering mRNA, and well-studied genes may overlap
  the genes that define them; the next check is overlap with the subtype-defining gene list,
  and the confirmation is an independent cohort with subtype calls (e.g. GSE9891).

## Summary after round 4
Supported: the co-mention network predicts future literature links beyond popularity (H1, H4),
predicts known interactions a little (H2), and its links match tumour co-expression beyond degree
(H5, H6). Genes near the seeds carry more subtype information than random genes (H7, H7b;
exploratory). Not supported: any literature panel, module or weighting beats random genes for
OS, PFS, DSS or platinum response (H3 and earlier tests).

## Round 5: slides (written 2026-12-01, before any slide was tiled or any feature was computed)
Data: one frozen-section tumour slide (TS or BS) per patient from GDC TCGA-OV, for the 290 cohort
patients with a TCGA mRNA subtype (Proliferative 78, Immunoreactive 76, Mesenchymal 69,
Differentiated 67). Encoder: Phikon-v2 (open; UNI and the other gated models are not available to
us yet). Tiles: 224 px at about 0.5 um/px, tissue only, at most 4,000 per slide. Slide feature for
S1 and S2 = mean of the tile features. CV: 5-fold stratified on subtype, 5 repeats, fixed seeds.
- **S1 (gate).** Slide features predict the subtype. Ridge logistic regression, macro one-vs-rest
  AUC out of fold. Pass: 95% patient-bootstrap CI above 0.5. If S1 fails, S2 and S3 are not run.
- **S2.** Literature-module scores are easier to predict from slides than random gene sets.
  Module score = mean z-scored mRNA of the module's genes (modules of corpus 4,011 with >= 3
  genes in mRNA). Model: ridge regression on the slide feature; statistic: out-of-fold Pearson r.
  Null: 20 random sets per module, same size, from the network genes in mRNA.
  Pass: one-sided Mann-Whitney (module r > null r) p < 0.05.
- **S2b (the strict form of S2).** As S2, but each null set also matches its module on within-set
  mean pairwise r (co-expression), because a co-expressed set has a stronger score signal and
  H5 showed that modules are co-expressed. Matching: the 20 of 5,000 random draws with the
  nearest mean r. Pass: p < 0.05.
- **S3.** An attention MIL model (ABMIL) for subtype gains from an auxiliary task that predicts the
  literature-module scores, more than from the same auxiliary task on random gene sets (same
  number and sizes). Arms: none, literature modules, random sets, Reactome sets (same number,
  best size match). Same folds for all arms. Pass: macro AUC (literature) - AUC (random) > 0,
  one-sided patient-bootstrap p < 0.05.
- Confirmatory: S2, S2b, S3 with Holm correction (x3). My expectation before the run: S1 pass,
  S2 pass, S2b unsure, S3 fail (290 patients is small for a multi-task gain).

## Round 6: gene-level slide predictability (written 2026-12-01, before running; the idea came
from the 276-patient preview of round 5, so a pass is a lead, not a confirmation)
Same 290 patients, folds and slide features as round 5. Per gene: RidgeCV from the mean tile
feature to the gene's z-scored mRNA, out-of-fold Pearson r (averaged over 5 repeats).
- **S4.** The 900 network genes are easier to predict from slides than genes outside the
  network. Null: 3 non-network genes per network gene, drawn from the same mRNA-SD decile
  (deciles over all eligible genes). Pass: one-sided Mann-Whitney p < 0.05.
- **S4b.** Inside the network, genes that the literature names more (weighted degree) are easier
  to predict. Pass: Spearman rho > 0, one-sided p < 0.05.
- **S4c (control for S4b).** As S4b, but partial Spearman with mRNA SD regressed out of both
  ranks. Pass: as S4b.
My expectation: S4 pass (well-studied genes are often immune, stromal and cycle markers that
show in H&E), S4b unsure, S4c weaker than S4b.
- S4 PASS (lead). Median out-of-fold r: network genes 0.217 (n 900) vs SD-matched non-network
  genes 0.137 (n 2,700), one-sided Mann-Whitney p = 5.3e-29.
- S4b FAIL. Spearman(weighted degree, r) = 0.033, p = 0.16.
- S4c FAIL. Partial Spearman with SD removed = 0.030, p = 0.18.
  Reading: being in the network matters, but how often the literature names a gene does not.

## Round 7: is S4 only expression connectivity? (written before running)
A gene that co-varies with many genes often tracks tissue make-up (immune, stroma, cycling),
which H&E shows. Network genes may be such hubs.
- **S5.** S4 holds against non-network genes matched jointly on mRNA-SD quintile and
  expression-connectivity quintile (25 bins). Connectivity = mean |Pearson r| of the gene with
  2,000 random reference genes (seed 0) over the 290 patients. Null: 3 genes per network gene
  from its bin. Same model and folds as S4. Pass: one-sided Mann-Whitney p < 0.05.
- **S5b (reported).** Median connectivity of network genes vs all other eligible genes.
My expectation: the gap shrinks a lot; S5 unsure.
- Round 5 results (290 patients; a 276-patient preview with 14 failed downloads is not counted):
  - S1 PASS. Macro AUC 0.800 (95% CI 0.764 to 0.835).
  - S2 FAIL. Median out-of-fold r: modules 0.257 vs size-matched random sets 0.282, p = 0.81.
  - S2b FAIL. vs co-expression-matched sets 0.423, p = 1. Image predictability of a gene-set
    score follows its co-expression; literature modules are below their co-expression match.
  - S3 FAIL. ABMIL macro AUC: none 0.807, literature 0.813, random 0.817, Reactome 0.820.
    Literature - random -0.0044 (95% CI -0.0124 to +0.0043), p = 0.84. Literature - none
    +0.0063, p = 0.074 (the preview showed +0.0146; it did not hold).
  - Holm over S2, S2b, S3: nothing passes.
- Round 7 results:
  - S5b. Median connectivity: network genes 0.105 vs others 0.094.
  - S5 PASS (lead). With non-network genes matched on SD quintile x connectivity quintile:
    median r 0.217 vs 0.178, one-sided Mann-Whitney p = 2.7e-09. Connectivity explains about half
    of the S4 gap (0.080 -> 0.039), and the rest stays.
  Open confounds: absolute expression level (the z-scored table does not hold it) and cohort;
  the next checks are raw RSEM expression level as a third matching variable, and an external
  cohort with slides and RNA (for example CPTAC-OV).

## Round 8 (written 2026-12-02, before running)
Finding before the round: the mRNA table is already z-scored per gene over the TCGA cohort.
Over the S4 genes, the mRNA SD has IQR 0.982 to 1.007. Thus the "SD-matched" nulls in H7b and
S4 matched almost nothing. H7b and S4 are in effect "vs random genes". S5 (connectivity) stays
the real control. This round replaces SD with controls that have a range.
- **H7c.** H7 holds when the genes that carry the most subtype signal are removed. Remove the
  1,500 eligible genes with the highest Kruskal-Wallis H (mRNA vs subtype, all cohort patients)
  from the ring pool and from the random pool. Then do H7 again (200 vs 200 panels of 30 genes,
  same CV). The 1,500 matches the gene count of the TCGA 2011 subtype clustering. Pass:
  Mann-Whitney one-sided p < 0.05.
- **H7d.** H7 holds against random panels matched on expression connectivity (S5 definition,
  2,000 reference genes, seed 0), quintile mix the same as each ring panel. Full pools.
  Pass: as H7.
- **S6.** S4 holds against non-network genes matched jointly on connectivity quintile and
  subtype eta-squared quintile (25 bins; eta-squared = fraction of the gene's mRNA variance that the
  four subtypes explain, 290 slide patients). Reason: network genes carry subtype signal (H7),
  and slides predict subtype (S1), so S4 can come only through subtype. Same model and folds
  as S4. Pass: one-sided Mann-Whitney p < 0.05.
- **S6b (reported, not tested).** As S6, but the target is the gene's mRNA with the subtype
  means removed (within-subtype expression). The subtype means use all 290 patients, so this
  is descriptive only.
- Holm x3 over H7c, H7d, S6. A pass in H7c or H7d is still a lead (H7 came from the data).
My expectation: H7c pass but with a smaller gap; H7d pass; S6 unsure, a smaller gap than S5.
- Round 8 results (S6, 290 patients):
  - Median subtype eta-squared: network genes 0.084 vs others 0.049.
  - S6 PASS (lead). Null matched on connectivity quintile x subtype eta-squared quintile: median r
    0.217 vs 0.196, one-sided Mann-Whitney p = 7.1e-05. The gap falls again (S4 0.080, S5 0.039,
    S6 0.021), but it stays.
  - S6b (reported). Within-subtype expression: median r 0.081 (network) vs 0.048 (matched),
    p = 3.8e-08. Slides predict network genes better also inside a subtype.
- Round 8 results (H7c, H7d; 200 panels per arm; new draws, so the H7 numbers move a little):
  - H7d PASS (lead). Full pools: ring panels 0.902 (IQR 0.888-0.911) vs random 0.842 (p 2.1e-52),
    SD-matched 0.851 (p 7.5e-46), connectivity-matched 0.869 (IQR 0.852-0.887), p = 4.2e-30.
    Median connectivity: ring genes 0.108 vs pool 0.097.
  - H7c PASS (lead). 140 of the 625 ring genes (22%) are in the top 1,500 subtype genes, vs 8.6% of
    all eligible genes. Without the top 1,500: 485 ring genes; ring 0.816 vs random 0.793
    (p 3e-21), connectivity-matched 0.801 (p 4.5e-13). The gap falls from 0.060 to 0.023 but stays.
  - Holm x3 over H7c, H7d, S6 (worst p 7.1e-05 x3): all pass.

## Summary after round 8
The literature network carries tumour biology that H&E shows. Slides predict the expression of
network genes better than random genes, also after matching on connectivity and on subtype
signal (S6), and also inside a subtype (S6b). Each control takes away a part of the gap
(0.080 -> 0.039 -> 0.021). Genes near the seeds hold subtype signal beyond the top subtype genes
and beyond connectivity (H7c, H7d). The network does not help as an auxiliary target for an
ABMIL subtype model (S3), and it does not help prognosis. All of this is one cohort (TCGA-OV).
Next: an external cohort with slides and RNA (CPTAC-OV) for S6, and with subtype calls for H7.

## Round 9: from co-mention to stated cause (written 2026-12-05, before running)
Question: the network links two genes when one sentence names both. That is association, not
cause. Can the corpus tell which gene acts on which?
Check of the old data first: the actionable-recommendation extraction (142 articles, 559
recommendations) tags each recommendation with genes from a fixed list of 65 prognosis genes
(for example, CA125 tagged as ACPP). It holds no gene-to-gene link and no direction, so it
cannot answer this. The new step goes back to the 4,011-article corpus.
- **Method.** Every sentence that names both genes of a network link (8,442 sentences) goes to
  an LLM (gpt-4.1-mini, JSON schema, cached). It returns only stated effects of one gene on
  the other (source, target, sign: activates / inhibits / unsigned) and the evidence type
  (experiment in this paper / cited or background / hypothesis). Co-expression, correlation,
  binding without direction and joint lists give no edge. A causal edge needs one sentence.
- **C1 (reported, not tested).** Fraction of the 4,613 links with a stated direction, and with
  experiment evidence.
- **C2.** Direction agrees with curated directed interactions (OmniPath, CollecTRI, kinase
  extra; downloaded 2026-12-05). Over causal edges whose pair has exactly one direction in the
  reference: fraction in the same direction. Pass: > 0.5, one-sided binomial p < 0.05.
- **C3.** Sign agrees with the reference sign (stimulation / inhibition, where the reference has
  one sign only). Pass: > 0.5, one-sided binomial p < 0.05.
- **C4.** Causal edges are in the reference (either direction) more often than co-mention
  links with no causal statement, after matching on co-mention article count (quintiles).
  Pass: Cochran-Mantel-Haenszel one-sided p < 0.05.
- Holm x3 over C2, C3, C4.
Limits written now: this is cause as the papers state it, not cause shown from data. TCGA
expression cannot give direction. Many stated effects are cell-line results.
My expectation: C2 pass (about 0.75), C3 pass (about 0.7), C4 pass.
- Change before the run (2026-12-05): the OpenAI key has no credits, so the model is local
  qwen3:14b (Ollama on the Mac, temperature 0, no thinking). To fit a laptop run, a sentence must
  also hold a cause verb cue (activat, inhibit, induc, regulat, ... see CUE in the script).
  The 2,175 findings embedded in index.html (603 articles) are a second input, one finding plus
  its evidence text per unit. Input: 1,564 corpus sentences + 102 findings = 1,666 units.
  A 40-sentence qwen3:8b trial read co-mutation and drug-inhibitor sentences as gene effects; the
  prompt now excludes both. Pass rules stay as written.

## Round 10: do the tiers help predict new links? (written 2026-12-05, before running)
Context: the paper uses tiers only to draw the network (Figure 2) and as survival panels (which
failed). The temporal result (H1) uses link structure, not tiers. Question: does a gene's tier
(network distance from the 10 seeds TP53, BRCA1, BRCA2, PIK3CA, KRAS, ARID1A, CCNE1, MYC, NF1,
RB1) tell which unlinked pairs become links in later papers?
Setup as H1: split 2022, same vocabulary and candidates (reproduced first: 305 of 124,487,
AUC 0.842 -> 0.882). Tiers are computed on the network of papers up to 2022 only. Tier of a
gene = its distance from the nearest seed (T0 = seed; no path = one past the last ring).
Pair features: the smaller and the larger tier of the two genes.
- **H8.** Tiers predict new links beyond popularity. AUC(popularity + tiers) minus
  AUC(popularity), same 5-fold logistic model, gene bootstrap 2,000. Pass: one-sided p < 0.05
  and 95% CI above 0.
- **H8b.** Tiers add beyond popularity + structure. AUC(popularity + structure + tiers) minus
  AUC(popularity + structure). Pass: as H8.
- **H8c (reported, not tested).** New-link rate by tier pair, observed / expected, where
  expected = the out-of-fold popularity model's summed probability in that cell. Splits 2019 to
  2024 for H8 as robustness.
- Holm x2 over H8, H8b.
My expectation: H8 pass (pairs near the seeds link more than popularity says), H8b fail or small,
because distance to the seeds is a coarse version of the structure scores.
- Round 10 results (corpus 4,011, run on the Mac; the reproduction matched H1 exactly):
  Tiers in the 2022 network: T0 10, T1 162, T2 116, T3 52, T4 19, T5 1, no path 149 genes.
  - H8 FAIL. AUC popularity 0.842 -> popularity + tiers 0.857; gain +0.0151 (95% CI -0.0078 to
    +0.0345), p = 0.095.
  - H8b FAIL. popularity + structure 0.882 -> + tiers 0.880; gain -0.0013 (95% CI -0.0081 to
    +0.0040), p = 0.64. Tiers add nothing beyond the structure scores.
  - H8c (reported). New-link rate falls with tier, and much faster than popularity expects:
    seed-seed 7/8 (123x expected), seed-T1 60/883 = 6.8% (11.2x), seed-T2 1.3% (2.3x),
    T1-T1 0.72% (1.8x), T1-T3+ 0.08% (0.3x). Pairs that touch a seed hold 97 of 305 new links
    from 4,100 of 124,487 candidates (3.3%).
  - Robustness, AUC gain from tiers over popularity (no bootstrap): 2019 +0.026, 2020 +0.060,
    2021 +0.010, 2022 +0.015, 2023 +0.017, 2024 +0.029. Positive at every split.
  Reading: the tiers show WHERE new links come (near the seeds, far above what popularity
  predicts), but as a ranking feature they are a coarse version of the structure scores. The
  claim "the network helps predict new findings" rests on structure (H1), and tiers are its
  picture. Figure: results/literature_over_time/temporal_tiers_split2022.png.

## Round 11: are the hand-picked seeds special? (written 2026-12-05, before running)
The 10 seeds were chosen by hand (known ovarian cancer drivers). Round 10 setup (split 2022,
full distance rings, no top-N cut). Statistic per seed set: AUC(popularity + tiers) minus
AUC(popularity), same 5-fold logistic model, plus the observed / expected new links over pairs
that touch a seed. Seed sets of 10 genes, all from the 2022 network (509 genes):
- random: 100 sets drawn uniformly (numpy seed 0);
- popularity-matched random: 100 sets, each hand seed replaced by a random gene from the same
  decile of older-article count (seeds excluded);
- popular: the 10 genes named in the most articles up to 2022 (no later papers used).
- **H9.** Hand seeds give a larger tier gain than random seeds. Empirical p = (number of random
  sets with gain >= hand gain + 1) / 101. Pass: p < 0.05.
- **H9b.** As H9 against the popularity-matched sets. Pass: as H9.
- **H9c (reported, not tested).** Gain of the popular seeds, and where hand seeds fall.
- Holm x2 over H9, H9b.
My expectation: H9 pass (random genes are mostly obscure), H9b unsure, popular seeds about as
good as hand seeds.
- Round 11 results (split 2022, 100 sets per control arm):
  - H9 FAIL. Tier gain: hand seeds +0.0151 vs random median +0.0137, empirical p = 0.41.
  - H9b FAIL. vs popularity-matched median +0.0191, p = 0.82 (matched sets do a little better).
  - H9c (reported). The 10 most-named genes up to 2022 are EGFR, BRCA1, TP53, KRAS, BRAF, BRCA2,
    ALK, PIK3CA, MET, ERBB2 (EGFR, ALK, MET: the corpus holds many lung cancer panel papers).
    Their tier gain is +0.0244, above 99 of 100 random and 88 of 100 popularity-matched sets, and larger than the hand seeds.
  - Reported, not tested (the O/E was a listed statistic but no pass rule): new links on pairs
    that touch a seed, observed / expected from popularity: hand seeds 4.15, popular seeds 2.98,
    random median 0.82 (max 3.30), popularity-matched median 1.20 (max 1.98). No control set
    reached the hand seeds' value.
  Reading: as a ranking feature, tiers from the hand seeds are no better than tiers from any
  10 genes. But the hand seeds' direct neighbours are where new links appear, about 4 times
  more than popularity predicts, and no random or matched seed set shows this. This is a
  descriptive result found after the plan, so it needs its own pre-registered test (for
  example on the 2023 split) before any claim.

## Round 12: do tiers predict how soon a link is found? (written 2026-12-05, before running)
Network and tiers from papers up to the split year; same candidates as H1 (pairs not linked by
then). Discovery year of a pair = year of its 2nd later article naming both genes in one
sentence (the H1 link rule). Time to discovery = discovery year - split year. Pairs not
discovered by 2026 are censored at 2026 - split. Primary split 2019 (7-year window: 2020 to 2026);
2022 reported (4 years). Pair tier = the smaller tier of the two genes (T0..T3, T3 = 3 or more
or no path). Two seed sets: hand seeds (the 10 of the paper) and popular seeds (the 10 genes named
in the most articles up to the split year).
- **H10.** Lower tier, sooner discovery, beyond popularity (hand seeds). Cox model: time to
  discovery ~ pair tier (numeric) + log1p popularity and log1p degree of both genes. HR per tier
  step with a 95% CI from a gene bootstrap (200 resamples, pair weight = product of the genes'
  counts). Pass: CI upper bound < 1.
- **H10b.** As H10 with the popular seeds. Pass: as H10.
- **H10c (reported).** HR(hand) vs HR(popular), difference with its bootstrap CI (same resamples).
- Figure: x = pair tier, y = time to discovery (median and spread over discovered pairs) for both
  seed sets, plus cumulative discovery curves per tier (Kaplan-Meier, 1 - S).
- Holm x2 over H10, H10b.
Caveats now: the corpus grows fast (140 articles in 2019, 887 in 2026), so most links are found
late in any tier; only comparisons inside one split are fair.
My expectation: H10 pass, H10b pass, HRs similar.
- Change during the run (2026-12-05): the first try at split 2022 stopped. A gene-bootstrap Cox
  fit did not converge (singular matrix). All Cox fits (point estimate and bootstrap, both
  splits) now use a ridge penalty of 0.01 (lifelines penalizer). The 2019 numbers from the
  unpenalised first try are not used.
- Round 12 results (Cox with penalizer 0.01, gene bootstrap 200):
  - Split 2019 (21,523 candidate pairs, 633 found 2020 to 2026). Share found by 2026, hand seeds:
    T0 11.2%, T1 2.9%, T2 0.5%, T3+ 0.5% (popular seeds: 10.6%, 3.1%, 0.5%, 0.6%). Among found
    pairs, median years: T0 4, T1 3, T2 5, T3+ 5.5 (both seed sets).
  - H10 (hand): HR per tier step 0.753 (95% CI 0.516 to 0.988), bootstrap p = 0.030. Passes
    its CI rule, but FAILS after Holm x2 (0.060).
  - H10b FAIL (popular): HR 0.918 (95% CI 0.792 to 1.286), p = 0.44.
  - H10c (reported): HR hand - HR popular = -0.165 (95% CI -0.534 to -0.031).
  - Split 2022 (reported): hand HR 0.898 (0.733 to 1.019, p 0.045); popular 0.930 (0.823 to
    1.079, p 0.19); difference -0.032 (-0.154 to +0.014).
  Reading: without adjustment, pairs near the seeds are found far more often (T0 about 20x T2+),
  but that is mostly popularity. After the popularity and degree adjustment, the hand-seed tiers
  keep a weak signal (HR about 0.75 per step at 2019) and the popular-seed tiers keep none. The
  signal does not survive Holm. Among found pairs, tier does not change how many years it takes
  (T1 is even a little faster than T0): tiers predict WHETHER a link comes, not how soon.
  The corpus grows fast in late years, so "years to discovery" is mostly "when the papers
  were written".
- Round 9 results (qwen3:14b local, 1,666 units, 1,616 model calls + 50 cached):
  - C1 (reported). 91 stated effects -> 55 directed edges on 54 of the 4,613 links (1.2%);
    22 edges with experiment evidence; signs: 29 activates, 23 inhibits, 2 unsigned, 1 conflicting.
    Only about 5% of the units held a stated gene-on-gene effect.
  - C2 FAIL. Direction agrees with the reference on 15 of 23 edges (0.652), p = 0.105.
  - C3 PASS. Sign agrees on 16 of 17 edges (0.941), p = 1.4e-4 (Holm 2.7e-4).
  - C4 PASS. Links with a stated effect are in the reference 29/54 vs 654/4,559 for the others;
    CMH over 5 article-count strata z = 7.58, p = 1.7e-14.
  Reading: when the model says one gene acts on another, the pair is very often a curated
  interaction and the sign is nearly always right, but the direction is right only about two
  times in three (reversed: e.g. CCNB1 -> CDK1, SMAD3 -> TGFBR1, BRAF -> KRAS). The yield is
  small (55 edges), and many sentences come from other cancers or diseases. A hand read of the
  first 39 hits gave about 60 to 70% precision. Treat the network as exploratory; a bigger
  model and a human-checked sentence set are needed before a claim.
  Files: results/causal_network/ (causal_edges.csv, causal_sentences.csv, validation.json),
  nets/gene_causal_network.html.

## Round 13: shortest-path tiers vs all paths to the seeds (written 2026-12-05, before running)
Idea (Nafiz): a tier keeps only the shortest path to a seed. Keep every path instead: a gene
can be 1, 2 and 3 steps from the seeds at once, with a weight for each.
- Walk profile of gene g: w_k(g) = sum over seeds s of (W^k)[s, g], k = 1, 2, 3, where W is the
  older network weighted by article counts. Pair features: log1p of the smaller and the larger
  w_k of the two genes, k = 1..3 (6 features). Tier features as in round 10 (2 features).
- Models: popularity + tiers, popularity + walks; score = AUC gain over popularity, same
  5-fold logistic model and candidates as H1.
- Seed sets per split: hand (the paper's 10), popular (10 most-named genes in papers up to the
  split), random (20 sets of 10 network genes, numpy seed 0; gain = mean over the 20).
- Splits 2019, 2020, 2021, 2022, 2023 (train on papers up to the year, predict links after it);
  the average over the 5 splits is the headline. 2024 is left out (97 new links only).
- **H11 (hand), H11b (popular), H11c (random).** Walks give a larger gain than tiers. Pass: walk
  gain > tier gain at all 5 splits (one-sided sign test p = 1/32 = 0.031). Holm x3.
- Reported: popularity + structure at each split, as the reference.
Caveat now: walks use 6 features against 2 for tiers; the gain of the extra features is part
of the comparison, and walks are a seed-centred cousin of the structure scores.
My expectation: walks beat tiers at most splits for all three seed sets, with a small margin;
neither reaches popularity + structure.
- Round 13 results (20 random sets per split; AUC is out of fold):
  Mean AUC over the 5 splits (2019 to 2023): popularity 0.835; + structure 0.881.
    hand seeds:    + tiers 0.861, + all paths 0.869
    popular seeds: + tiers 0.867, + all paths 0.869
    random seeds:  + tiers 0.857, + all paths 0.867
  Walks beat tiers at 5 of 5 splits for each seed set (sign test p = 0.031 each), but the
  Holm x3 threshold cannot be met with 5 splits (0.031 x 3 = 0.094): H11, H11b and H11c all
  FAIL after Holm. This was a design error in the plan: 5 splits cannot carry 3 tests with a
  sign test. The direction is the same in all 15 comparisons.
  Reading: keeping every path to the seeds helps more than keeping only the shortest one, most
  for random seeds (+0.010) and hand seeds (+0.008), least for popular seeds (+0.002). With all
  paths, the seed choice almost stops mattering (0.867 to 0.869). Neither beats the plain
  structure scores (0.881), which need no seeds at all. At 2020 the hand-seed walks
  (0.862) slightly exceed structure (0.859); at every other split structure wins.
  Figure: results/literature_over_time/temporal_seed_compare.png.

## Round 14: wider cue filter for the causal network (written 2026-12-05, before running)
Round 9 sent to the model only sentences with a cause verb cue (31 stems). Of the 8,597 units
that name both genes of a link, it kept 1,666 and dropped 6,931 (mostly gene panel lists).
A count of stems in the dropped units gave a second cue set (CUE_WIDE in the script): transcription
and chromatin words (transcri, promoter, chromatin, ChIP, luciferase, reporter), binding and
signalling (bind, ligand, recruit, sequester, signaling, axis, cascade, feedback, crosstalk,
upstream, downstream, effector, substrate), modifications (ubiquitin, acetylat, methylat,
sumoylat, neddylat, glycosylat, cleav, proteasom, turnover, half-life), quantity verbs
(stimulat, elevat, augment, potentiat, boost, amplify, accumulat, diminish, impair, abrogat,
ablat, disrupt, antagoni, counteract, dampen, prevent, limit, ...), control verbs (modulat,
control, govern, affect, influenc, confer, contribut, facilitat, favor, protect, maintain,
rescue, revers, compensat), outcome phrases (caus, result in, lead to, led to, give rise),
location (translocat, nuclear, export, secret) and loss-of-function (knockout, siRNA, shRNA,
CRISPR, lost, loss, deletion of, via). Left out on purpose: expression, level, higher/lower,
pathway, interact, associat, correlat, role, involv (in a 5-sentence sample per stem these
were lists or correlations).
New units: 715 (705 sentences, 10 findings). Same model (qwen3:14b, temperature 0), prompt and
cache, so the 1,666 round 9 units are cache hits and only the 715 new units are model calls.
Same tests C1 to C4 and pass rules as round 9, on the union of 2,381 units.
My expectation: about 30 to 60 more stated effects; C3 and C4 still pass; C2 unchanged.

## Round 15: all remaining sentences, on the lab GPUs (written 2026-12-05, before running)
The 6,216 units that neither cue set matches (8,597 minus 2,381) go to the same model, prompt
and settings (qwen3:14b, same Ollama build bdbd181c33f2, temperature 0, default context).
They run on sugaree and jackstraw (A100 40 GB each, rebooted 2026-12-05 for an NVIDIA driver
mismatch), half on each (--uncued-only --shard 0/2 and 1/2). The server caches are then copied
into code/data/causal-llm-cache, and the final network is built on the Mac with --all-sentences
(all cache hits) over all 8,597 units.
Report: stated effects and edges from the uncued units alone (the cue filter's miss rate), then
C1 to C4 on all 8,597 units with the round 9 pass rules.
Caveat now: a GPU can give a slightly different answer than the Mac for the same prompt; each
unit is answered once, so this does not mix two answers for one unit.
My expectation: the uncued units give few effects (most are lists and panels), about 20 to 50.
- Round 14 and 15 results (2026-12-05). The Mac run of round 14 was stopped at 354 of 715 units
  (Nafiz); sugaree answered the other 361. Round 15 ran on sugaree and jackstraw (3,108 units each,
  about 15 minutes each at 3 to 4 units per second). Final build on the Mac: 8,597 units, all cached.
  Stated effects by unit set: round 9 cues (1,666 units) 91; new cues (715) 7; no cue (6,216) 9.
  The 31-stem round 9 filter found 91 of the 107 effects (85%) from 19% of the units.
  - C1 (reported). 107 stated effects -> 62 directed edges on 61 of 4,613 links (1.3%);
    29 with experiment evidence; signs: 32 activates, 28 inhibits, 1 unsigned, 1 conflicting.
  - C2 FAIL. Direction agrees on 18 of 27 edges (0.667), p = 0.061.
  - C3 PASS. Sign agrees on 19 of 20 edges (0.95), p = 2.0e-5 (Holm 4.0e-5).
  - C4 PASS. 33/61 vs 650/4,552 in the reference; CMH z = 8.04, p = 4.6e-16.
  Reading: the cue filter was not the limit. Wider cues and all sentences add 16 effects and 7 edges.
  The limit is that few sentences state one gene acting on another, and the model's recall on
  them. Round 9 outputs are kept in results/causal_network/round9/.

## Round 16: fragment filter, sign rule, qwen3.8:27b (written 2026-12-05, before running)
A read of the 7 new round 14/15 edges found 5 without support: table fragments ("22, EGFR → ALK"),
PDF font garbage, an association, and two signs taken from a mutation ("BRCA1 mutation prevents
recruitment of RAD51" read as BRCA1 inhibits RAD51). Changes:
- Units with fewer than 6 words or a U+FFFD character are skipped (MIN_WORDS). 8 words was tried
  first and cut 5 correct effects from lines that a PDF line break split. 8,597 -> 7,535 units.
- Prompt rule: the sign is the effect of the normal source gene; the effect of a mutation, loss,
  deletion, knockdown or inhibition of the source is reversed.
- Model qwen3.8:27b (Ollama, digest 22130167c4c2, temperature 0), on sugaree and jackstraw.
Pilot first (Nafiz): every unit with a round 15 effect that passes the filter, plus 150 random
units with no round 15 effect (seed 0), through qwen3.8:27b with the new prompt. Compare by hand
with the round 15 answers. Go on to the full run only if the new model keeps the correct edges,
drops or fixes most wrong ones, and adds few false effects on the 150.
Full run: all 7,535 units, --all-sentences --shard 0/2 and 1/2, then C1 to C4 as round 9.

## Round 14: full rings instead of the top 10 per tier, overall survival (written 2026-12-05, before running)
Round-1 style tier test (tier_null_test.py: ridge Cox, mRNA + CNA, alpha tuned in inner CV,
5-fold x 5 repeats, out-of-fold C-index, TCGA-OV OS) but each tier holds ALL genes of its
distance ring, not the top 10 by strength. Rings from the full corpus (4,011 articles), seeds
T0, min 2 articles, cohort gene vocabulary (build_tiers.vocab): T0 10, T1 147, T2 103, T3 39
genes (survival/data/literature_rings_full.json).
Panels: T1, T2, T3, T0+T1, T0+T1+T2, T0..T3 (T0 is the round-1 panel). Null: 100 random gene
sets of the same size from the same pool (numpy seed 0); fewer than round 1 (500) because one
fit of 150 genes takes about 50 s.
- **H12.** At least one full-ring panel beats random panels of its size. Pass: one-sided
  empirical p < 0.05 after Holm x6.
My expectation: fail; bigger panels add noise, and random large panels capture the same
broad expression programmes.
- Restart (2026-12-06 05:31). The first run was stopped after 9 h with no output: each of the
  10 workers also started its own BLAS threads (load about 90 on 10 cores). Rerun with one
  thread per worker, progress output and each null size saved when done. Same panels, same
  null sets (numpy seed 0, same draw order), same pass rule.
- Round 16 pilot A (qwen3.8:27b, no thinking, old line split, 232 units): 28 of 82 old-effect
  units same, about 9 fixed signs, about 30 correct drops, about 12 real effects lost, 0 effects
  on 150 random units. Too strict. Cause found: think off and a grammar-forced JSON answer
  (typical answer 6 tokens); and the sentence split cut at every line break (82% of text lines
  end mid-sentence), so many units were fragments.
- Fixes: react-gpt PR #3 (join_lines/split_units; with think on, no format, schema in the prompt,
  lenient JSON parse, thinking kept in the cache). Units are now whole sentences: 8,382 units
  (8,249 sentences + 133 findings) from 1,519 articles. Script: --think, MIN_WORDS 6.
- Pilot B (qwen3.8:27b, think on, whole sentences, 235 units = 85 with an old effect + 150
  random): effects on 54 of 85 and 4 of 150. Hand read of all 89 units with an answer: about 88%
  of edges right (old prompt about 60 to 70%). Pain points: ligand-receptor pairs dropped (5),
  arrows in test-order lists read as effects (2), pathway names handled both ways (about 8),
  a drug sentence leaked (1), one answer as a Markdown table (1).
- Pilot C plan: prompt rules for all four (ligand activates receptor; pathway or axis name alone
  gives nothing; arrows in lists/tables give nothing; drug reminder at the end), per-unit
  failure handling, same 235 units through the real pipeline. Go to the full run (all 8,382
  units, think on, about 12 hours on two A100s) if no systematic error type remains.
- Pilot C results (same 235 units, real pipeline, think on): 0 errors, 0 unparsed; effects on
  54 of 85 and 2 of 150. Of the 20 changes from pilot B, all four pain points are fixed
  (ligand-receptor found 5x, list arrows 0, pathway names 0 in all 6, drug sentence 0). Weak
  edges left: ARID1A -> EZH2 (drug sensitivity), KRAS -> EGFR (target is the downstream
  pathway). Hand estimate about 95% of edges right. Go: full run.
- Full run (round 16): 8,382 units, qwen3.8:27b, think on, --all-sentences --shard 0/2 (sugaree)
  and 1/2 (jackstraw), started 2026-12-05 about 22:00 PT. Spot checks every 30 minutes.
- 2026-12-05: all earlier causal outputs (rounds 9, 14, 15: qwen3:14b, line-piece units) were
  deleted (Nafiz): their edges were about 60 to 70% right. Rounds 9 to 15 above stay as history
  only; do not use their numbers. Round 16 is the only causal network.

## Round 17: does the stated cause and sign add to the paper's expression results? (written 2026-12-05, before the round 16 network exists)
The paper says a co-mention leaves direction and mechanism open. The round 16 network gives a
sign (activates / inhibits) and a direction for some links. TCGA-OV data as in H5/H6:
mrna_ov_tcga.csv (z-scores), cna_ov_tcga.csv (copy number), patients with both. Edges: round 16
causal_edges.csv, consensus sign activates or inhibits, both genes in the tables.
- **H12 (sign).** Tumour co-expression follows the stated sign: Pearson r of the two genes is
  higher for "activates" edges than for "inhibits" edges. One-sided Mann-Whitney. Pass: p < 0.05.
  Reported: fraction of activates edges with r > 0 and of inhibits edges with r < 0.
- **H13 (direction).** Copy number of the source moves the target's mRNA in the stated direction
  more than the reverse. For each signed edge: f = sign x Spearman(CNA source, mRNA target),
  r = sign x Spearman(CNA target, mRNA source). One-sided Wilcoxon signed-rank on f - r. Pairs
  whose two CNA profiles correlate above 0.5 (co-amplified neighbours) are dropped first.
  Pass: p < 0.05.
- **H14 (mechanism links).** Links with a stated effect have stronger tumour co-expression than
  co-mention links without one, matched on article count (the 5 quintile strata of C4).
  Statistic: mean |r| difference; null: 10,000 shuffles of the causal label inside strata.
  Pass: one-sided p < 0.05.
- Holm x3 over H12, H13, H14.
Limits written now: about 100 to 150 edges, so power is low, H13 most of all. Text states can
come from other cancers or cell lines; TCGA-OV is one cohort; copy number is not randomised
(a weak instrument, not causal proof).
My expectation: H14 pass, H12 pass, H13 fail or weak.
- Spot check 1 (22:19, about 10% done, 0 errors): 5 sampled effects, 3 right. Wrong: a patient
  table row read as KRAS activates SMO; "repressors in the MYC network family" read as MYC
  inhibits TERT. Change: table rows (units starting with "|", 153 of 8,382) are skipped in the
  final build; the run goes on (answers are cached per unit).
- Round 16 results (2026-12-06). Both halves ended (sugaree 0 failed, jackstraw 1 failed unit:
  thinking longer than num_predict). Final build on the Mac from the caches: 8,229 units (table
  rows skipped), LPA edges dropped. Spot checks every 30 minutes, 11 checks: 110 sampled effects,
  100 right, 7 wrong, 3 borderline (about 91%); no error type repeated enough to rerun.
  - C1 (reported). 250 stated effects -> 91 directed edges on 87 of 4,613 links; 22 with
    experiment evidence; 65 activates, 16 inhibits, 10 unsigned. 64 edges rest on one article.
  - C2 PASS. Direction agrees on 37 of 47 edges (0.787), p = 4.9e-5. (Failed in rounds 9-15.)
  - C3 PASS. Sign agrees on 37 of 38 edges (0.974), p = 1.4e-10.
  - C4 PASS. 54/87 vs 629/4,526 in the reference; CMH z = 11.89, p = 7.0e-33.
- Round 17 results (sugaree, 299 patients, 81 signed edges in the mRNA table):
  - H12 FAIL. Median r 0.122 (activates, n=65) vs 0.083 (inhibits, n=16); p = 0.038, Holm
    0.076. 78% of activates edges have r > 0; only 31% of inhibits edges have r < 0.
  - H13 PASS. Signed Spearman(CNA source, mRNA target) +0.021 vs reverse -0.019 (79 pairs);
    Wilcoxon p = 0.0015, Holm 0.0044. Small effect.
  - H14 FAIL. Mean |r| 0.229 (77 links with a stated effect) vs 0.182 (4,536 others), matched
    shuffles p = 0.052, Holm 0.076.
  Reading: the stated direction leaves a trace in tumour data. The copy number of the stated
  source shifts the target's mRNA the stated way more than the reverse, but the effect is small,
  copy number is not randomised, and 79 pairs is a small set. Activating edges co-express
  positively, but inhibiting edges do not co-express negatively (feedback, and only 16 such
  edges). Links with a stated effect co-express more by 0.047, short of the rule.
  Files: results/causal_network/ (causal_edges.csv, causal_sentences.csv, validation.json,
  expression_tests.json), nets/gene_causal_network.html.

## Round 18: causal network vs co-mention network for predicting new links (written 2026-12-06, before running)
Question: does the stated-effect (causal) network predict new links better than the co-mention
network? Two feature networks x two target networks, at split years 2020 to 2025 (train on
articles up to year x, predict links first seen after x; corpus runs to 2026).
- Feature network, built from articles up to x: co-mention (H1 rules, link = 2+ articles) or
  causal (pair with a stated effect in 1+ article, direction ignored).
- Features: popularity (articles naming each gene up to x) and, from the feature network, degree,
  common neighbours, Adamic-Adar, resource allocation. Class-balanced logistic regression,
  5-fold out-of-fold probabilities (as H1).
- Target co-mention: the H1 candidates and labels (unlinked up to x; 2+ later articles = new,
  exactly 1 left out).
- Target causal: pairs the extraction read (the 4,613 full-corpus co-mention links), with no
  stated effect up to x; new = a stated effect in 1+ article after x. Restricting to links
  removes the trivial signal "is it a co-mention link at all", because every causal pair is a
  link by construction.
- Cells: (1) causal -> co-mention, (2) causal -> causal, (3) co-mention -> causal,
  (4) co-mention -> co-mention. Each also reports popularity alone.
- **H15.** For new co-mention links, causal features beat co-mention features: AUC(1) > AUC(4)
  in all 6 splits (sign test p = 0.016).
- **H16.** For new causal links, causal features beat co-mention features: AUC(2) > AUC(3) in all
  6 splits.
Causal network: 161 pairs from 101 articles (current causal_sentences.csv). Up to 2020 it holds
only 42 pairs, so its features are zero for most genes. New causal pairs after x: 112 (2020) down
to 15 (2025).
My expectation: H15 fail (the causal network is too small); H16 fail or weak.
- Round 18 results (2026-12-06). Mean AUC over 2020 to 2025:
  new co-mention links: popularity 0.861, + causal features 0.862, + co-mention features 0.894;
  new causal links: popularity 0.660, + causal features 0.750, + co-mention features 0.858.
  **H15 FAIL** (causal beats co-mention in 0 of 6 splits). **H16 FAIL** (0 of 6).
  Causal features add nothing for new co-mention links. For new causal links they add to
  popularity, but co-mention features add more. New causal pairs are few (36 in 2020 down to
  6 in 2025), so the causal-target AUCs are noisy.
  Note: react-gpt split_units now joins PDF line breaks (react-gpt PR #3), so sentence co-mentions
  differ from H1 (2022 split: 189,289 candidates and 1,191 new here vs 124,487 and 305 in H1).
  The comparison inside this round uses one splitter for all cells.

## Round 19: co-mention and causal features together (written 2026-12-06, before running)
Same splits, targets and model as round 18. New feature set "both": popularity + the five
structure features of the co-mention network + the five of the causal network.
- **H17a.** For new co-mention links, both beats co-mention alone in all 6 splits.
- **H17b.** For new causal links, both beats co-mention alone in all 6 splits.
My expectation: H17a fail (causal adds nothing in round 18); H17b fail or small.
- Round 19 results (2026-12-06). Mean AUC over 2020 to 2025, both vs co-mention alone:
  new co-mention links 0.895 vs 0.894 (+0.0008; higher in 5 of 6 splits): **H17a FAIL**.
  new causal links 0.850 vs 0.858 (-0.0077; higher in 4 of 6): **H17b FAIL**.
  The causal features add nothing that the co-mention features do not already carry. In 2024
  (14 new causal pairs) the extra 5 features cost 0.07 AUC: overfit on few positives.

## Round 20: does co-mention structure predict causal links beyond discussion volume? (written 2026-12-06, before running)
Round 18 cell 3 (co-mention features -> new causal links, AUC 0.858 vs 0.660 for popularity) may
only mean "pairs discussed more get causal sentences": every causal statement is also a
co-mention. Same splits (2020 to 2025), candidates and causal labels as round 18.
- Baseline: popularity of both genes + the pair's co-mention articles up to x + the pair's
  co-mention articles after x (the later count uses future data on purpose: it is the control).
- Model: baseline + co-mention structure (degree of both genes, common neighbours, Adamic-Adar,
  resource allocation). Logistic regression, 5-fold out-of-fold, per split.
- **H18.** Mean over the 6 splits of AUC(model) - AUC(baseline) > 0, one-sided gene-bootstrap
  p < 0.05 (1,000 resamples; each resample reweights pairs in every split by the product of
  their genes' counts).
- Reported, not tested: the same gain over a baseline without the later count.
My expectation: fail or small; most of the 0.858 is discussion volume.
- Round 20 results (2026-12-06). New causal links, mean AUC over 2020 to 2025:
  baseline with co-mentions before and after x 0.877 -> 0.895 with co-mention structure,
  gain +0.0181 (95% CI -0.0681 to +0.0821), p = 0.249, higher in 4 of 6 splits: **H18 FAIL**.
  Reported only: baseline with co-mentions up to x 0.633 -> 0.858, gain +0.2244 (CI +0.0322 to
  +0.4517), p = 0.014, 6 of 6.
  Reading: the later co-mention count alone takes the AUC from about 0.63 to 0.877. Most of the
  round 18 result is discussion volume: pairs that are named together more after x get more
  causal sentences. Co-mention structure predicts future causal links in advance (0.858 with
  only data up to x), but we cannot show it predicts causation beyond later discussion.

## Round 21: causal edges added to the co-mention graph (written 2026-12-06, before running)
Same splits, candidates, targets and model as round 18. New feature network "merged": the
co-mention links up to x plus every causal pair up to x (a stated effect in 1+ article,
direction ignored), as one graph. Features: popularity + the five structure features of the
merged graph (the same columns as "co-mention", so the model size does not grow).
- **H19a.** For new co-mention links, merged beats co-mention in all 6 splits.
- **H19b.** For new causal links, merged beats co-mention in all 6 splits.
Also printed: how many causal pairs each split adds that are not already co-mention links.
My expectation: fail; few causal pairs are new edges, so the merged graph is almost the same.
- Round 21 results (2026-12-06). Causal pairs that are new edges: 27 (2020) to 58 (2025), on a
  co-mention graph of thousands of links. Mean AUC over 2020 to 2025, merged vs co-mention:
  new co-mention links 0.894 vs 0.894 (+0.0001, higher in 4 of 6): **H19a FAIL**;
  new causal links 0.856 vs 0.858 (-0.0016, higher in 3 of 6): **H19b FAIL**.
  The added edges are too few to change the graph's structure.

## Round 22: sociotechnical features (Ashok, Khan et al., JSS 2026) per gene (written 2026-12-06, before running)
The JSS paper's 13 features describe a whole project network per month. Here each is computed
on one gene's neighbourhood at split year x, so that it can rank gene pairs. Social network =
gene co-mention graph up to x (link weight = articles); technical network = gene x article
graph up to x; mixed = the causal graph up to x.
 1 s_num_nodes: neighbours; 2 s_avg_clustering_coef: clustering coefficient of the gene;
 3 s_graph_density: density of its ego network; 4 s_num_component: components of the ego network
 without the gene; 5 s_weighted_mean_degree: mean link weight to its neighbours;
 6 s_net_overlap: neighbours named with it in year x and in year x-1;
 7 t_graph_density: density of the gene x article sub-network of its articles;
 8 t_num_dev_per_file: mean genes per article that names it; 9 t_num_dev_nodes: distinct genes in
 those articles; 10 t_num_file_nodes: articles naming it; 11 t_num_file_per_dev: links / genes in
 that sub-network; 12 t_net_overlap: min(its articles in year x, in year x-1);
 13 st_num_dev: neighbours that are also in the causal graph.
Pair columns: the min and the max over the two genes of each feature (26 columns, log1p).
Same splits (2020 to 2025), candidates, targets and model as round 18.
- **H20a.** For new co-mention links, popularity + sociotechnical beats popularity + the five
  structure features in all 6 splits.
- **H20b.** Same for new causal links.
Also reported: popularity + structure + sociotechnical.
My expectation: H20a fail (these are node features; pair features such as common neighbours
carry the link signal); H20b fail or mixed.
Round 23 (planned after this run, written before it runs): the same features per quarter from
publication dates (OpenAlex), as a time series before the cut-off.
- Round 22 results (2026-12-06). Mean AUC over 2020 to 2025:
  new co-mention links: popularity 0.861, + structure 0.894, + sociotechnical 0.895,
  + structure + sociotechnical 0.912 (above structure alone in 5 of 6 splits; 2025 lower, 51 new).
  new causal links: 0.660, 0.858, 0.843, 0.842.
  **H20a FAIL** (sociotechnical beats structure in 3 of 6). **H20b FAIL** (1 of 6).
  Reported only: the two sets together add +0.018 AUC for new co-mention links over structure
  alone. This is the largest gain over structure in any round. A pre-registered test is needed.

## Round 14 stopped (2026-12-06)
Nafiz stopped the round 14 rerun before it ended. Saved partial nulls (sizes 10, 39, 103; not in
the repo): T0 C 0.554 p 0.099; T3 0.549 p 0.168; T2 0.548 p 0.426. H12 has no final result.

## Round 23: sociotechnical features per quarter, as a time series (written 2026-12-06, before running)
Nafiz asked for monthly windows grouped by 3 months. OpenAlex refused the requests (daily limit),
so the dates come from Crossref (`published`, else `issued`) by DOI (code/fetch_article_dates.py).
Coverage: 3,474 articles with a DOI, 3,373 dated, 3,270 with a month. The Crossref year equals the
article's year for 2,620 of 3,049; 238 differ by one year (online vs print), the rest are probably
wrong DOI matches. Rule: an article gets a quarter only if its Crossref year equals its year and
Crossref gives a month (2,620 articles). The other articles stay in the yearly features and the
targets, but are in no quarter.
Features: for split x, the 8 quarters of years x-1 and x. Per quarter q, the 13 round 22
features with the network window = the articles of q (a link needs 1 article), cur = q,
prev = q-1. Pair columns: min and max per feature and quarter (8 x 26 = 208, log1p).
Same splits (2020 to 2025), candidates, targets and model as round 22.
- **H21a.** For new co-mention links, popularity + structure + quarterly series beats
  popularity + structure + yearly sociotechnical (round 22) in at least 5 of 6 splits, with a
  mean gain above 0.
- **H21b.** Same for new causal links.
Also reported: popularity + quarterly series alone, against popularity + yearly sociotechnical.
My expectation: H21a fail (most genes have no article in most quarters, so the 208 columns are
mostly zeros and add noise); H21b fail (6 to 36 new causal links per split, too few for 208 columns).
Results (2026-12-06), mean AUC over 2020 to 2025:
  new co-mention links: + structure + yearly sociotechnical 0.912, + structure + quarterly 0.877
  (higher in 4 of 6 splits: 2020 to 2023; much lower in 2024 and 2025, 245 and 51 new links).
  Alone: yearly 0.895, quarterly 0.862.
  new causal links: yearly 0.842, quarterly 0.761 (lower in 6 of 6). Alone: 0.843, 0.716.
  **H21a FAIL** (4 of 6, mean gain -0.036). **H21b FAIL** (0 of 6, mean gain -0.081).
  As expected: 208 sparse columns overfit when there are few new links. Quarterly series add a
  little in the early splits with more than 800 new co-mention links (+0.003 to +0.027).

## Round 24: genes of the "activates" causal edges for survival (written 2026-12-06, before running)
Nafiz asked if the genes of the causal network predict survival, with only the green
(activates) edges. Panel: every gene on an "activates" edge of results/causal_network/causal_edges.csv
(65 edges, 82 genes, all 82 in TCGA-OV mRNA + CNA). Model and CV as before (survival_cv.Cohort:
ridge Cox, mRNA + CNA, clinical covariates age, stage, grade, residual unpenalized, 5-fold x 5
repeats, 299 patients, OS). Null: 200 random 82-gene panels from all eligible genes, and 200
panels matched on mRNA SD deciles (as ring_vs_random.py).
- **H22.** OS C-index of the green panel is above clinical only and above the 95th percentile of
  the 200 random panels (empirical one-sided p < 0.05).
Reported only: the SD-matched null; the panel for "inhibits" edges and for all causal edges;
PFS and DSS for the green panel against clinical only.
Note: before I wrote this, one check run gave green panel 0.626, clinical only 0.622 (OS). The
random null was not run. Expectation: fail (literature gene panels failed for OS in rounds 1 to 8).
Run on the Mac (sugaree refused the SSH key on 2026-12-06).
Results (2026-12-06), OS C-index: activates panel (82 genes) 0.626, clinical only 0.622.
  200 random 82-gene panels: median 0.615, 95th percentile 0.628, p = 0.090.
  SD-matched: median 0.617, 95th percentile 0.628, p = 0.109.
  **H22 FAIL** (above clinical only, but not above the 95th percentile of random panels).
  Reported only: inhibits panel (25 genes) 0.610; unsigned (15) 0.623; all causal genes (104) 0.628.
  Green panel against clinical only: PFS 0.530 vs 0.554; DSS 0.604 vs 0.622 (both lower).
  The causal genes do not predict survival better than random genes, as for the co-mention panels.

## Round 25: literature tiers without the articles that use TCGA data (written 2026-12-07, before running)
The CPMDS talk abstract says that we separate independent knowledge from findings that come from
TCGA itself. A tier gene can predict TCGA-OV survival only because an article found it in TCGA-OV.
Article groups: "TCGA" = the article text matches `\bTCGA\b|Cancer Genome Atlas` (case-insensitive;
1,079 of 4,011 articles), "other" = the remaining 2,932. Tiers as in build_tiers.build (sentence
co-mentions, links in 2+ articles, the 10 T0 seeds, ranked by link strength, 10 genes per tier,
T1 to T3) from all articles, from "other" only and from "TCGA" only. Score: out-of-fold OS C-index
(survival_cv.Cohort, mRNA + CNA, 299 patients). Null: 500 random 10-gene panels from the eligible genes
in no tier panel (numpy seed 0). Script: survival/tier_tcga_split.py.
- **H23.** At least one of T1, T2, T3 built from the "other" articles beats the random panels:
  empirical one-sided p < 0.05 after Holm x3.
Reported only: the same for the "all" and "TCGA" tiers; T0 (the seeds) is the same panel in every group.
Expectation: fail, as for every literature panel before; if the "TCGA" tiers do better than the
"other" tiers, that points to circularity.
Results (2026-12-07; run on the Mac, 4.4 min). The script's regex found 1,068 TCGA articles, not the
1,079 written above (that count came from a shell grep without word boundaries); "other" = 2,943.
Null: 500 random 10-gene panels, median C 0.519, 95th percentile 0.564.
  "other" tiers (no TCGA articles): T1 0.477 (p 0.92), T2 0.488 (p 0.85), T3 0.539 (p 0.24).
  **H23 FAIL** (no tier near p 0.05; Holm not needed).
  Reported only: T0 seeds 0.554 (p 0.10, same panel in every group). "all" tiers: T1 0.487 (0.86),
  T2 0.544 (0.20), T3 0.537 (0.27). "TCGA" tiers: T1 0.488 (0.85), T2 0.484 (0.88), T3 0.550 (0.13).
  Reading: tiers from articles that never touch TCGA do not predict TCGA-OV survival, and tiers from the
  TCGA articles do not do better either. No sign of circularity, and no prognostic signal in any group.
  The T1 panels (EGFR, BRAF, ERBB2, ALK, MET ...) are mostly lung and colon cancer drivers.

## Round 26: pre-registered test of the causal forecast on new cutoffs (written 2026-12-09, before running)
Round 20 reported, but did not test, that co-mention structure forecasts new causal links beyond the
pair's prior co-mention count (mean AUC 0.633 -> 0.858, splits 2020 to 2025). This round tests that
claim on cutoffs that no causal-link model has seen: 2016, 2017, 2018 and 2019 (2015 has only 9 new
pairs). Same script, candidates, labels, features and model as rounds 18 and 20
(code/causal_vs_comention_links.py --splits 2016-2019 --out results/causal_network/round26).
Gene list: symbols in both TCGA-OV mRNA and CNA headers (17,463); it reproduces the round 18 2020
counts exactly (3,285 candidates, 36 new).
Known before writing (counts only, no model fit): candidates / new causal pairs per cutoff:
2016 1,239 / 27; 2017 1,672 / 26; 2018 2,131 / 31; 2019 2,696 / 33.
- **H24 (primary).** New causal links: AUC(popularity + prior co-mention count + co-mention structure)
  minus AUC(popularity + prior co-mention count), mean over the 4 cutoffs > 0. One-sided gene-bootstrap
  p < 0.05 (1,000 resamples, as H18), and the gain is positive at 3 or more of the 4 cutoffs.
- **H24b.** As H24 with the pair's co-mention count after the cutoff added to the baseline (the H18
  control on the new cutoffs). Pass: one-sided gene-bootstrap p < 0.05.
- Holm x2 over H24, H24b.
Limits written now: the cutoffs are new, but the corpus is not. A pair with its first stated effect
after 2020 is a positive here and in rounds 18 to 20, so the labels overlap. The features and model
were chosen on 2020 to 2025. The early networks are small (127 to 269 genes up to 2017 to 2019). A
fully independent test needs articles from after 2026 or another corpus.
My expectation: H24 pass; H24b fail (as H18).
- Round 26 results (2026-12-09; run on the Mac, 33 s; sugaree was not reachable). Candidates and new
  pairs match the counts written above. New causal links, mean over 2016 to 2019:
  **H24 PASS.** popularity + prior co-mention count 0.656 -> 0.845 with co-mention structure, gain
  +0.1896 (95% CI +0.0201 to +0.4249), one-sided p = 0.0150 (Holm 0.030), higher in 4 of 4 cutoffs.
  **H24b FAIL.** with the later count in the baseline: 0.797 -> 0.879, gain +0.0826 (95% CI -0.0115
  to +0.1990), p = 0.0509 (Holm 0.0509), higher in 4 of 4 cutoffs.
  Also printed (same models as rounds 18 to 22): popularity 0.684, + co-mention structure 0.844,
  + causal structure 0.741 (0 of 4 above co-mention), both 0.843, merged 0.844.
  Reading: the round 20 forecast now holds as a pre-registered result on cutoffs that no causal-link
  model had seen: co-mention structure, from earlier papers only, forecasts which links later get a
  stated effect beyond the pair's prior co-mention count. Beyond later discussion the gain is larger
  than at 2020 to 2025 (+0.083 vs +0.018) and positive at every cutoff, but it misses the rule
  (p = 0.051). The labels overlap with rounds 18 to 20, so this is not an independent corpus.
  Files: results/causal_network/round26/.

## Round 27: SemMedDB as an outside outcome and baseline (written 2026-12-09, before any SemMedDB data was downloaded)
Question: does our co-mention network forecast new gene links in the wider literature, beyond
PubMed-wide gene popularity and beyond a network built from all of MEDLINE? Choices made with Nafiz
(2026-12-09): SemMedDB, cutoffs 2016 to 2022, H1 and H2 outcomes split by predicate type, our 4,011
articles kept in the labels, main claim "ours adds beyond SemMedDB".
Data: SemMedDB semmedVER43 (final release; MEDLINE baseline 2022 + updates to 2024-05-08), tables
PREDICATION and CITATIONS. The UMLS licence request was submitted on 2026-12-09; this rule is written
before the files exist on any of our machines.
- Genes. Subject and object concepts with a gene semantic type (gngm; aapp only if it carries an Entrez
  Gene ID), mapped by Entrez Gene ID to human symbols (NCBI gene_info, taxon 9606). If an Entrez ID is
  missing, an exact match of the concept name to a symbol is used. Only symbols in the vocabulary of
  rounds 18 to 26 (the same filters) are kept. Self pairs are dropped. Year = CITATIONS PYEAR.
- SemMedDB link (H1 type): any predicate between the two genes, either direction, in a citation.
  SemMedDB effect (H2 type): INHIBITS, STIMULATES, CAUSES, AUGMENTS or DISRUPTS, either direction.
- Features at cutoff x (citations up to x only): PubMed-wide popularity = SemMedDB citations naming
  each gene; SemMedDB structure = degree of each gene, common neighbours, Adamic-Adar and resource
  allocation in the SemMedDB gene graph (link = 2+ citations); our structure = the same five features in
  our co-mention network up to x (rounds 18 to 26). Pair columns as before; log1p; class-balanced
  logistic regression; 5-fold out-of-fold AUC; mean over the 7 cutoffs 2016 to 2022.
- Candidates and labels, H1 type: pairs of genes that are both in our co-mention network up to x, with no
  link in our network and no SemMedDB link up to x. Positive = SemMedDB link in 2+ distinct citations
  after x (to 2024); negative = none after x; exactly one later citation is left out (as H1).
- Candidates and labels, H2 type: our full-corpus co-mention links (as rounds 18 to 26) with no SemMedDB
  effect up to x. Positive = SemMedDB effect in 1+ citation after x; negative = none.
- **H25 (stronger popularity).** H1 type: AUC(PubMed-wide popularity + our structure) minus
  AUC(PubMed-wide popularity), mean over cutoffs.
- **H26 (main: ours adds beyond SemMedDB).** H1 type: AUC(PubMed-wide popularity + SemMedDB structure +
  our structure) minus AUC(PubMed-wide popularity + SemMedDB structure).
- **H26b.** As H26 for the H2 type, with the pair's prior co-mention count in our corpus in both models.
- Pass rule for each: mean gain > 0 with one-sided gene-bootstrap p < 0.05 (1,000 resamples, pair weight =
  product of the genes' counts, as H18) and a positive gain at 5 or more of the 7 cutoffs. Holm x3.
- Reported, not tested: head-to-head mean AUCs (PubMed-wide popularity alone; + SemMedDB structure;
  + our structure; our corpus popularity + our structure), and the number of candidates and positives
  per cutoff.
Limits written now: our articles stay in the SemMedDB labels, so the outcome is not independent of our
corpus; SemMedDB covers titles and abstracts only and SemRep precision is modest; follow-up ends in
May 2024, so the 2022 cutoff has about 1.4 years; a link in SemMedDB is literature attention, not
biology. Any change forced by the data format (for example gene coding) is logged here before the run.
My expectation: H25 pass; H26 small or fail (SemMedDB structure carries most of the signal); H26b fail.
- Round 27 data-format decisions (2026-12-10, after the download and the gene mapping counts, before any
  model fit). Files: the MySQL dumps semmedVER43_2024_R_PREDICATION.sql.gz and _CITATIONS.sql.gz (same
  content as the CSV files), parsed by code/semmeddb_extract.py: 130,480,189 of 130,480,195 predications
  and 37,233,341 of 37,233,341 citations read; 29,109,382 predications have a gngm or aapp argument.
  Gene list: the round 26 list (symbols in both TCGA-OV mRNA and CNA headers, 17,463; read_genes drops
  the 50 ambiguous symbols, as before). Some well-known genes are not in it (for example PTEN, TGFB1,
  MTOR), and none of them are in our 900-gene network either.
  Entrez IDs map with NCBI Homo_sapiens.gene_info (downloaded 2026-12-10). Argument rows: one Entrez ID
  mapped to a list symbol 9,972,835; several Entrez IDs with exactly one list symbol 255,612 (kept);
  several list symbols 827,322 (dropped: an argument that maps to more than one gene is left out);
  Entrez ID not on the list 1,743,072; gngm with no Entrez ID: 74 rows match a symbol by name,
  3,831,284 do not; aapp with no Entrez ID 16,521,121 (dropped, as the rule says).
  "No SemMedDB link up to x" for H1-type candidates means no citation up to x with any predicate between
  the two genes (stricter than the 2+ citations of a graph link). Labels count citations with PYEAR from
  x+1 to 2024 (some PYEAR values are invalid, up to 5664; they are dropped). H2-type candidates keep the
  rounds 18 to 26 restriction that both genes are in our network up to x. The bootstrap keeps the
  out-of-fold predictions fixed and resamples the genes of the candidate pairs (as H18). Pass uses the
  Holm-adjusted p. Code: code/semmeddb_baseline.py.
- Round 27 results (2026-12-10, sugaree, about 15 min). 3,902 articles with a year; SemMedDB mapped to
  15,387 list genes in 3,230,025 citations, 187,803 gene pairs (413,637 pair citations, 187,162 with an
  effect). Candidates / new per cutoff 2016 to 2022, H1 type: 4,073/78, 6,126/66, 18,547/78,
  31,130/77, 72,253/81, 125,521/58, 187,775/23; H2 type: 915/99, 1,277/87, 1,613/65, 2,043/63,
  2,477/59, 2,833/45, 3,007/27.
  **H25 FAIL.** H1 type, PubMed-wide popularity 0.850 -> 0.862 with our structure, gain +0.0113 (95% CI
  -0.0079 to +0.0296), p = 0.127 (Holm 0.202), positive at 6 of 7 cutoffs.
  **H26 FAIL.** popularity + SemMedDB structure 0.863 -> 0.874 with our structure, gain +0.0111 (95% CI
  -0.0070 to +0.0279), p = 0.101 (Holm 0.202), positive at 5 of 7 (gains near zero from 2019 on).
  **H26b FAIL.** H2 type, popularity + SemMedDB structure + prior co-mention count 0.718 -> 0.763 with our
  structure, gain +0.0445 (95% CI -0.0119 to +0.1194), p = 0.065 (Holm 0.195), positive at 7 of 7.
  Reported, not tested (mean AUC): H1 type: PubMed-wide popularity 0.850, + SemMedDB structure 0.863,
  + our structure 0.862, + both 0.874, our corpus popularity + our structure 0.749. H2 type: 0.700,
  0.711, 0.754, 0.764, 0.618.
  Reading: against a PubMed-wide popularity baseline, our network adds little to the forecast of new
  SemMedDB links (+0.011, not significant), and the round 1 to 26 gains over our own corpus popularity
  do not carry over to this stronger baseline. SemMedDB structure and our structure add about the same
  amount, and our structure adds about +0.011 on top of SemMedDB structure. For new SemMedDB effects on our links the gain is larger and positive at every cutoff, but it
  misses the rule. My expectation was H25 pass, H26 small or fail, H26b fail; H25 was wrong.
  Files: results/semmeddb/round27/ (SemMedDB rows are not in the repo; UMLS licence).

## Round 28: new ovarian cancer corpus from a documented PubMed search (written 2026-12-19, before any network or model is built from it)
Why: the corpus of 4,011 articles is not an ovarian cancer corpus. 3,088 articles came from a search for
H&E image and lung, breast and prostate biomarker papers. Only 972 of 4,011 name "ovar" in the first
4,000 characters. All results in rounds 1 to 27 describe that mixed cancer corpus.
Source: PubMed, through NCBI E-utilities. Publication years 2000 to 2026. Full text: PMC open-access XML.
The exact query is in code/pubmed_corpus.py (topic block AND gene block). Criteria, applied in this order:
- E1 not in English. E2 not an original research article (PubMed type or title says review, meta-analysis,
  editorial, comment, letter, case report, guideline, erratum, retracted; also preprints). E3 no abstract.
- E4 animal-only study (MeSH Animals without Humans). E5 ovarian cancer is not the focus: the title does not
  name ovary / ovarian / HGSC / HGSOC / granulosa cell tumour, and the abstract names them fewer than 2 times.
- E6 no open-access full text in PMC. E7 duplicate title.
- Include: every record that passes E1 to E7. No record is selected by the genes it names.
How the criteria were set: two pilot rounds on titles, abstracts and record counts. Pilot 1 (40,781 records)
let in endometrial cancer papers and missed molecular papers that do not say gene, expression or pathway; the
gene block was widened and E5 was added. Pilot 2: 100 random inclusions read by an AI assistant (title; abstract
when the title did not name the ovary), 99 on topic; 40 of 40 test articles had full text. No co-mention or
outcome was computed. A human check of the sample is still open.
Screen: 46,607 records; 12,791 included. E6 18,654, E2 9,427, E5 3,232, E1 1,697, E4 501, E3 304, E7 1.
Limits: open-access articles only; 2026 is not complete in PubMed; MeSH indexing lags for recent articles.

### Round 28 result: why 305 and 1,191 positives (2026-12-19)
Old corpus, cutoff 2022, counts only. Splitter that cuts at PDF line breaks: 124,487 candidates, 305 positives.
Splitter that joins them first (react-gpt b880a07): 189,289 candidates, 1,191 positives. Everything else equal.
The line-break join is the full cause. Locked from here on: the joining splitter, on PMC XML text.
Corpus accepted by Nafiz 2026-12-19: 12,791 included, 12,779 with full text (12 have no text body and are skipped).

## Round 29: forward-in-time test on the new corpus (written 2026-12-19, before any model is fitted or any pair outcome is counted)
Text: title, abstract, body paragraphs and figure captions. No Methods, tables, references or supplements.
Genes: 17,463 TCGA symbols minus codons, the react-gpt ambiguous list, 8 reference genes and 21 symbols that mostly name
reagents, suppliers or other things (code/gene_pairs.py). That list was set on gene counts up to 2018 only.
Link = same sentence in >= 2 articles. Known before writing: network size up to 2016 / 2018 / 2020 / 2022 =
870 / 1,226 / 1,864 / 2,790 genes and 2,569 / 4,100 / 7,436 / 13,526 links.
Design: cutoffs c = 2018, 2020, 2022; outcomes in 2019-20, 2021-22, 2023-24. Candidates: all pairs of network genes unlinked at c.
Positive: >= 2 articles in the window; zero or one is negative. Model: logistic regression trained at cutoff c-2,
whose outcomes are known at c, then frozen. 2025-26 stays reserved and is not looked at.
- Attention model: both genes' article count, degree, articles in the last two years and growth; the pair's one prior article and its age.
- Neighbour model: the same plus shared neighbours, Adamic-Adar, resource allocation.
Tests: 2,000 gene resamples, the same genes in all windows, scores held fixed. Holm over the two.
- **H27 (primary).** Mean average precision over the three windows is higher for the neighbour model.
- **H28.** Total positives in the top 100 over the three windows is higher for the neighbour model.
Pass: Holm p < 0.05 and 95% CI above 0.
Reported only: AUC; strata (no / one prior mention, low attention, no seed gene); the same run without sentences that name
more than 10 genes (panel lists). Limit: the intervals do not include refit or article sampling.

### Round 29 results (2026-12-19, sugaree)
- Mean average precision over three windows: attention 0.0324 -> with neighbours 0.0574; gain +0.0250 (95% CI +0.0171 to
  +0.0368), p = .0005, Holm .001. **H27 PASS.** Positive in every window (0.044 -> 0.075, 0.028 -> 0.055, 0.025 -> 0.042).
- Positives in the top 100: 11 / 11 / 13 -> 21 / 25 / 20; gain +31 (95% CI -1 to +64), Holm p = .033. The interval
  holds 0, so **H28 FAIL** by the rule. Say "more in every window, but uncertain"; do not call it significant.
- Reported: AUC 0.914 / 0.894 / 0.936 -> 0.937 / 0.915 / 0.946. Without sentences of more than 10 genes: H27 +0.0251
  (CI +0.0156 to +0.0390), H28 +25 (CI -3 to +52). Both genes at or below the median article count: hits 2 / 4 / 5 -> 1 / 3 / 3,
  so there is no sign of a better shortlist for little-studied genes.
- Parser faults found after this run: "IL-6-induced" is missed, and "C-6" counts as C6. The locked parser stays the main
  result. A run with both faults corrected is reported as a sensitivity check (forward_test/strip).

## Round 30: network against STRING and TCGA co-expression on the new corpus (written 2026-12-19, before running)
Articles up to 2024 only (10,275); 2025-26 stays reserved. Links as in round 29; the export drops the two-letter false hits.
- **H29.** Neighbours add to the attention model for STRING v12.0 associations (experiments or databases >= 0.4) among the
  2022 candidates. 5-fold out-of-fold AUC gain, gene bootstrap 2,000. This refits the model to STRING labels, as H2 did.
- **H30.** Links have higher mean |r| in TCGA-OV than 1,000 degree-preserving rewired networks (as H5).
- **H30b.** H30 holds in the network built without the articles that name TCGA (3,218 of 10,275).
Pass: one-sided p < 0.05 after Holm x3 (H29 also CI above 0). Reported: without same-prefix pairs; modules vs STRING and Reactome.

## Round 31: do the top-ranked pairs have tumour support? (written 2026-12-19; no GSE9891 expression value has been read)
Known: sample and probe descriptions of GSE9891 only. 285 samples, one per patient; the malignant serous subset is used.
Corpus: articles up to 2024 without the 1,724 that name GSE9891, Tothill, AOCS, Kaplan-Meier Plotter, CSIOVDB,
curatedOvarianData or Oncomine anywhere, references included. Train at cutoff 2020, rank at 2022 (round 29 models). Both
rankings keep only pairs whose genes have a probe on GPL570. The top 100 of each model and the matched controls are
committed to git before the expression values are read. Probe per gene: highest mean.
- **H31 (primary).** Mean |Pearson r| of the neighbour model's top 100 minus the attention model's top 100 is above 0 in GSE9891.
  Interval: 2,000 patient resamples, paired. Pass: 95% CI above 0.
- **H31b.** Each neighbour pick against up to five lower-ranked pairs matched on prior mention, article counts, degrees and
  recent articles (caliper 0.25 SD). Interval: 2,000 gene resamples. Pass: 95% CI above 0.
- **H32 (robustness).** As H31 in TCGA-OV, after a rebuild without the articles that name TCGA.
Reported: leave each gene with 5 or more pairs out; without same-prefix pairs; without pairs within 10 Mb; pairs with no later
mention; purity (ABSOLUTE) and subtype adjustment in TCGA-OV; STRING experimental share.
Decision for the paper (Filkov's plan): if H31 passes, report its size with supported and failed examples; if only the
ranking improves, lead with research attention; if the interval is wide, report the range.

### Round 31 results (2026-12-19, sugaree; lists frozen in commit 73f0a9e before the values were read)
- GSE9891, 246 malignant serous tumours, 23 pairs in both lists. Mean |r|: neighbours 0.249, attention 0.132; difference
  +0.117 (95% CI +0.096 to +0.130). **H31 PASS.** All pairs of the same genes: 0.144, so the attention list is no better than
  an average pair. Range when one frequent gene is left out: +0.106 to +0.126.
- Without same-prefix pairs +0.107 (CI +0.087 to +0.121); without pairs within 10 Mb +0.116; pairs with no later mention +0.094
  (CI +0.074 to +0.109; 54 vs 67 pairs).
- Matched controls exist for only 43 of 100 picks (105 controls): 0.322 vs 0.211, difference +0.111 (gene-resampling CI -0.002 to
  +0.245). **H31b FAIL**, by a small margin.
- TCGA-OV, 302 tumours, rebuilt without articles that name TCGA: 0.175 vs 0.113, difference +0.061 (CI +0.046 to +0.072).
  **H32 PASS.** Adjusted for purity +0.042 (CI +0.026 to +0.051, 292 tumours), for subtype +0.052 (CI +0.036 to +0.061, 293 tumours).
  Matched, TCGA-OV: +0.066 (CI -0.096 to +0.275), 22 picks only.
- STRING experimental evidence >= 0.4: 5 vs 3 pairs of 100 (GSE9891 lists), 11 vs 4 (TCGA lists). Small counts.
- Limit: the H31 and H32 intervals resample patients. They do not cover the choice of genes and pairs.

### Round 30 results, part 1 (2026-12-19, sugaree)
- STRING, 3,701,100 candidate pairs of 2022, 26,889 in STRING: AUC 0.693 -> 0.715, gain +0.0215 (95% CI +0.0155 to +0.0279),
  p = .0005; average precision 0.028 -> 0.043. Network up to 2024: 3,452 genes, 20,145 links, 70 modules (15 stable).
- TCGA-OV co-expression: mean |r| of links 0.252 vs 0.139 rewired (max 0.141), p = .001; without same-prefix pairs 0.248 vs 0.138.
  23.9% of links are in STRING vs 3.4% rewired. H30b still runs; Holm follows when it ends.

## Round 32: reported effects on the new corpus (written 2026-12-19, before the extraction; a 48-sentence speed test was run, its answers not read)
Articles up to 2024. Units: sentences that name both genes of one of the 20,145 links and hold a verb cue of either cue set of
round 14. Same model (qwen3.8:27b, digest 22130167c4c2, temperature 0, thinking on) and same prompt as round 16; context 8,192
tokens. Not the same as round 16: no sentences without a cue (they gave 2 effects in 150 pilot units), no findings from the old
explorer page, no Methods or reference text. Units are read in a fixed random order. Only complete runs are analysed.
- **H33a, b, c** = C2 (direction), C3 (sign), C4 (enrichment in OmniPath), rules of round 9, Holm x3.
- **H34a, b, c** = H12 (sign), H13 (copy number direction), H14 (stronger co-expression), rules of round 17, Holm x3.
- **H35 (forecast).** Candidates at cutoff c = 2018, 2020, 2022: pairs already linked at c with no stated effect up to c.
  Positive: a stated effect in either direction in an article of (c, c+2]. Model trained at c-2, then frozen. Attention features
  of round 29, with the pair's number of articles up to c in place of the 0/1 history; plus the three neighbour scores. Mean
  average precision gain, 2,000 gene resamples. Pass: one-sided p < 0.05 and 95% CI above 0. Later co-mentions are not used as
  a feature. Effects marked experiment are scored separately, and only described if a window has fewer than 30.
Human audit: two reviewers (Nafiz, Lakshmi Mohandas), blinded, on the directed edges (all, or a random 100 if there are more) and
on 200 rejected units: read but no effect, and not read because no cue matched, weighted by sampling fraction.

### Round 32 amendment: the serving engine (written 2026-12-19, before the full run; 96 pilot answers of each engine were compared)
The extraction now runs on vLLM 0.31.0 with cyankiwi/Qwen3.8-27B-AWQ-INT4 (revision e3a70090, an AWQ 4-bit build of
Qwen/Qwen3.8-27B, apache-2.0), 8,192-token context, temperature 0, thinking on, prefix caching on. Reason: measured throughput
on the same 96 sentences on sugaree's A100 was about 250 answers per hour with Ollama (its parallel slots did not work) and
2,931 per hour with vLLM. An Ollama-shaped shim keeps the client and its cache keys unchanged.
Engine comparison, same 96 sentences, same prompt: 91 of 96 gave the same set of effects; 37 effects from Ollama's
Q8_0 build, 31 from the vLLM AWQ build, 25 from both; 0 answers could not be parsed. The differences are in long gene lists
(for example 5 STAT3 pairs called "activates" by one and "unsigned" by the other). The sample cannot say which build is more
accurate; the human audit must. The round 16 network (old corpus, Ollama Q8_0) is not merged with this one.
All 39,734 units are read again with vLLM, so that one engine produces every number of this round. Estimated 14 hours on sugaree.
Rules H33 to H35 do not change.
- Amendment 2 (2026-12-19, after 1,545 of 39,734 units): 39 units hit the 4,096-token output limit while thinking, and 14 of them
  failed all three attempts (about 0.9% of the units read). num_predict is raised to 7,000, which fits the 8,192-token context
  beside a prompt of about 900 tokens. That changes the cache key, so the 1,545 answers are discarded and every unit is read
  again at the new setting. No other setting changes, and no answer of the discarded run enters any result.
- Amendment 3 (2026-12-19, after 5 of 20 shards on sugaree): the remaining shards are split across two servers. Shards 0 to 11
  run on sugaree, shards 12 to 19 on jackstraw. Reason: a second job holds 8.8 GB of sugaree's GPU, which cut the rate to about
  860 answers per hour. Jackstraw gets the same engine: vLLM 0.31.0, the same model snapshot e3a70090, the same context of 8,192,
  num_predict 7,000, temperature 0, thinking on, and the same shim, so every cache key and the recorded engine string stay equal.
  No rule and no setting of the extraction changes.

### Round 33 (written 2026-12-19, before the runs): the panel studies again on the new corpus
The corpus changed (46,607 records screened, 12,791 included, 12,779 downloaded from PMC; see round 29). Every test below
keeps its original rule, its original data and its original pass rule. Only the input network changes: modules, tiers and
distance rings now come from the new co-mention network (3,452 genes and 20,145 links at the 2024 cutoff, 70 modules).
- **H3r** = H3 of round 1, with the new tiers. Pass rule of round 1.
- **H7r, H7cr, H7dr** = H7, H7c, H7d of rounds 4 and 8, with the new rings. Pass rules of those rounds, Holm x3 over the three.
- **S2r, S2br, S3r** = S2, S2b, S3 of round 5, with the new modules. The slides, tiles, encoder, folds and seeds do not change,
  so S1 is not run again (it does not depend on the corpus); its result of round 5 stands.
- **S6r, S6br** = S6 and S6b of round 8, with the new network.
- **Module validation again** = round 26 rules (Louvain modules, degree-preserving rewiring null, Reactome enrichment).
A test that passed on the old corpus and fails now is reported as a failure. No rule, null model, fold or seed changes.
- Round 33 amendment 1 (2026-12-19, before the S6r rerun): the matched null of S4, S5 and S6 takes 3 non-network genes per
  network gene from the same bin. The new network holds 3,452 of about 17,000 eligible genes, so some connectivity x
  eta-squared bins hold fewer non-network genes than that. Rule now: take every remaining gene of the bin when 3 per gene is
  not available, and report how many genes the null is short. Nothing else changes. On the old corpus (900 network genes) the
  bins were large enough, so this rule did not apply there.

### Round 33 results, part 1 (2026-12-19, sugaree; new corpus, old rules)
- **H7r PASS (exploratory, as H7).** 2,965 eligible ring genes. Median macro AUC: rings T1-T3 0.8915 (IQR 0.8725-0.9066),
  random 0.8415 (p 1.1e-41), SD-matched 0.8497 (p 5.4e-31), connectivity-matched 0.8621 (p 1e-23). Clinical only 0.5804.
- **H7cr PASS.** After 1,500 top subtype-associated genes are removed (531 of them ring genes): rings 0.8136, random 0.7934
  (p 3e-18), SD-matched 0.7986 (p 7.3e-13), connectivity-matched 0.7987 (p 4.9e-11).
- **H7dr PASS** (the connectivity-matched arm above). Holm x3 over H7cr, H7dr, S6r: every p stays far below 0.05.
- **S2r FAIL.** 70 modules with >= 3 genes. Median out-of-fold r: literature 0.254, size-matched random 0.281 (p .49).
- **S2br FAIL.** Co-expression-matched sets 0.451 against 0.254 (p 1).
- **S4r PASS.** Network genes r 0.192 (n 3,452) against SD-matched others 0.161 (n 9,774), p 2.4e-19.
  **S4br PASS** (Spearman of weighted degree with r 0.132, p 2.9e-15) and **S4cr PASS** (SD removed, 0.131, p 5.7e-15).
- **S6r PASS.** Network genes keep the gap when the null matches connectivity and subtype eta-squared.
  Median subtype eta-squared: network 0.074 against others 0.047. **S6br (reported):** within-subtype r 0.063 against 0.028.
- **Module survival FAIL.** 0 of 70 modules beat random gene sets of the same size (BH q < 0.05, TCGA-OV overall survival).
- **H3r: PFS 0 of 3, DSS 0 of 3, platinum 0 of 3, subtype 3 of 3.** Subtype, clinical-only score 0.580, 500 null panels,
  30-gene panels: proximity 0.8929 (gain 0.052, q .034), hubs 0.9158 (gain 0.075, q .018), bridges 0.9020 (gain 0.061, q .020).
  The control (random ranking) reached 0.8772, gain 0.036, p .140, so it does not pass and the level is not flagged. After Holm
  over the four targets the three q values are .072, .060 and .068, all below the gate's 0.1. **H3r PASSES on subtype.**
  This differs from round 3, where the control also beat random genes and the gate flagged the level. Level 2 for subtype now runs.
- Reported, not part of H3: with the new tiers and clinical covariates, the T0+T1+T2 panel reached an out-of-fold C-index of
  0.630 for overall survival against a random-panel median of 0.616 (p .009, 1,000 null panels, mRNA and CNA, 299 patients).
- Round 32 amendment 4 (2026-12-20, during the merge): my first merge run had no OLLAMA_HOST, so react-gpt used its default
  endpoint http://localhost:11434, where another project's Ollama server runs. The run therefore made 107 answers with the wrong
  engine. Those answers have a different cache key (the endpoint is part of the key), so no correct-engine result could read
  them, and I deleted all 107 files. The cache holds 42,723 files again, every one of them from vLLM 0.31.0 with the
  snapshot e3a70090. The merge runs again with OLLAMA_HOST=127.0.0.1:11500. No rule changes.

### Corrections to rounds 32 and 33, and the rest of the plan (written 2026-12-20, before the runs named here)
Corrections:
- Round 33, part 1 gave "S4r 0.192 vs 0.161, p 2.4e-19" as the SD-matched test. That line came from the S6 run, so its null is matched
  on connectivity and subtype eta-squared. It is the **S6r** result. S4r and S5r had not been run. They run now.
- Amendment 1 lets short bins enter with fewer null genes. Those bins can hold the well-predicted genes, so the pooled test can favour
  the network. S4r, S5r and S6r now also report a rank test inside the bins (van Elteren) and a null median reweighted to the
  network's bin mix. S6r passes only if the stratified p is also below 0.05 after Holm.
- H3r, Level 2: the best configuration is PageRank, sentence links in 4 or more articles (Level 3: macro AUC 0.941). Level 3: 16 of the
  20 random-seed sets also beat random genes at p < .05 (AUC 0.865 to 0.941). Most of the subtype signal is thus a property of
  hub genes in the network, not of the ten seeds. The random-ranking control missed the flag rule by p = .140 against 0.1.
- Round 32: 39,734 units was the count before the last parser fix in the export. The final count is 42,073. The cache held about 41,830 answers
  (all vLLM) and 890 error records, not 42,723 answers.
- Round 32, merge: the merge run gave units that had failed a new set of attempts. I stopped it and deleted its 20 new files. The final merge
  reads the cache with the model server off: a unit that failed three attempts in its shard stays failed.
- Holm over H29, H30, H30b: p .0005, .001, .001 -> .0015, .002, .002. **H30b PASS** (links 0.214 vs rewired 0.126). All three pass.
Still to run, old rules, new network:
- **S3r** (rule of round 5). Holm x3 over S2r, S2br, S3r.
- **Weighted model r**: the network-weighted penalty model of round 3 for OS, PFS, DSS, platinum and subtype. Reported, as before.
- **H22r** = H22 of round 24, genes of the new "activates" edges. **H23r** = H23 of round 25, new corpus.
- H33 to H35 as written in round 32.
Not run again: H1, H4, H8 to H11, H15 to H24. They use the retrospective design (labels of the same period in training), which the
forward test of round 29 and H35 replace. Round 27 (SemMedDB) tested the old network and is not a result of the new one.

### Round 32 results (2026-12-20, sugaree)
Merge: 42,073 units, 157 failed all three attempts (0.4%). 11,862 stated effects; 8,925 lie on a co-mention link (4,646 experiment, 3,268 cited or
background, 1,011 hypothesis) from 1,889 articles. They give 2,226 directed edges on 2,064 of 20,145 links (10.2%): 1,463 activates,
463 inhibits, 255 unsigned, 45 conflicting. 1,239 edges have an experiment statement, 155 rest on hypotheses only, 1,532 on one article.
- **H33a PASS.** Direction agrees on 536 of 677 edges (79.2%), p = 2.2e-55. **H33b PASS.** Sign agrees on 416 of 460 (90.4%), p = 2.4e-77.
  **H33c PASS.** 750 of 2,064 links with an effect are in OmniPath, against 1,849 of 18,081 others; CMH z = 30.6, p = 1.2e-205. Holm x3: all pass.
- **H34a PASS.** Median r 0.112 (activates, n 1,463) vs 0.048 (inhibits, n 463), Holm p = 1.6e-9. But only 38% of inhibits edges have r < 0.
- **H34b PASS, very small.** 299 patients, 1,870 signed edges (56 of 1,926 dropped for correlated copy number): signed copy-number correlation
  +0.0048 in the stated direction, -0.0052 in reverse, Holm p = 1.3e-4.
- **H34c FAIL, opposite direction.** Links with a signed effect have lower mean |r| (0.196) than other links (0.258), p = 1.0.
- **H35 FAIL.** Mean AP over three windows: gain +0.0003 (95% CI -0.0177 to +0.0158), p = .51. Positives 76 / 94 / 107 of 3,617 / 6,545 / 12,058.
  AP 0.076 -> 0.083, 0.055 -> 0.049, 0.022 -> 0.021; hits in the top 100: 8/10/4 -> 10/5/2. Experiment statements only (27 / 47 / 48 positives):
  gain +0.0060 (CI -0.0080 to +0.0668), p = .24.
  Reading: the old claim that network structure helps rank later reports of effects (H24) does not hold in a forward test on this corpus.

### Round 33 results, part 2 (2026-12-20)
- **S4r PASS.** 0.192 vs 0.136 (SD bins, 10,356 null genes), p 4.5e-59; stratified p 1.3e-63. **S5r PASS.** 0.192 vs 0.156; stratified null median
  0.157, p 4.7e-45. **S6r PASS.** 0.192 vs 0.161 pooled, but 0.173 when the null is reweighted to the network's bins; stratified p 1.3e-23.
  Report the reweighted medians: the pooled null made the S6 gap too large (0.031 instead of 0.019). Gaps: 0.056, 0.035, 0.019.
- **H23r FAIL.** Tiers without TCGA articles (7,691): T1 0.536 (p .28), T2 0.478 (p .93), T3 0.502 (p .74); random median 0.519.
- **H22r, change before any result:** the activates edges now name 883 genes. Two features per gene for 299 patients does not converge in the
  ridge Cox model, and I stopped the run before it wrote a score. New rule, set on panel size only: genes of activates edges stated in 6 or
  more articles (60 edges, 75 genes; the old panel had 82). Null and pass rule of round 24 do not change.

### Round 33 results, part 3 (2026-12-20)
- **S3r FAIL.** ABMIL macro AUC: none 0.810, literature 0.819, random 0.817, Reactome 0.821. Literature - random +0.0017 (95% CI -0.0052 to
  +0.0087), p = .33. Reported: literature - none +0.0088 (CI -0.0010 to +0.0189). Holm over S2r, S2br, S3r: nothing passes.
- **H22r FAIL.** 75 genes, OS C-index 0.618; clinical only 0.622; random panels median 0.616, 95th percentile 0.629, p = .42. PFS 0.538 vs 0.554
  and DSS 0.586 vs 0.622 for clinical only.
- **Weighted model r (reported), OS:** all 3,452 genes with equal penalty 0.615; best metric (degree) 0.615; clinical only 0.622. No metric beats
  random weightings (smallest p = .55).
- **Weighted model r (reported), other targets** (best of nine metrics / equal penalty / clinical only): PFS 0.552 / 0.541 / 0.554; DSS 0.618 /
  0.611 / 0.622; platinum 0.581 / 0.577 / 0.594; subtype 0.959 / 0.957 / 0.580. No metric beats random weightings at p < .05 (smallest nominal p:
  PFS .097, DSS .097, platinum .19, subtype .065; nine metrics per target, no correction). No gain over clinical covariates for OS, PFS, DSS or platinum.
- Descriptive, after a co-author question: STRING associations in the top 100 of H29: 18 with neighbours, 5 without (1,000: 196 vs 61).
- Human audit sheets made with code/audit_sheets.py: 100 of 2,226 edges, 100 of 33,899 units read without an effect, 100 of 27,405 units without
  a cue. Not yet judged.

### Round 33 amendment (2026-12-20, after Filkov's plan check; decided by Nafiz)

- **Audit made smaller** before any row was judged: 50 edges, 25 units read without an effect, 25 units without a cue,
  taken from the 300-row key with seed 0 (`code/audit_sheets.py --shrink`). Sampling fractions scaled to match. Same two
  reviewers (Nafiz, Dr. Lakshmi). Wider intervals are accepted.
- **Balance of the matched shortlist comparison** reported (`code/shortlist_balance.py`, no model fit): standardised
  differences of the six matching variables, matched picks minus the mean of their controls. Prior pair mentions matched exactly.
- **STRING experimental support on the frozen lists** (already in result_*.json) goes into the paper as a descriptive sentence.
- **Article manifest** published: `results/corpus/screening.csv` (46,607 PubMed records: title, decision, reason, PMID, PMCID,
  DOI, year, journal).

## Round 34: co-author comments on mutation signs and tissue composition (written 2026-12-26, before any run)

Dr. Suryavanshi (molecular pathology) commented on the manuscript on 2026-12-26. Two comments need an analysis. The lists, the corpus and the
extracted statements do not change. Both analyses are post-review: we know the main results, and the rules below are fixed before the new values exist.
ChatGPT reviewed the plan before this entry.

- **H36 (signs).** The extraction prompt reversed the sign for every mutation of the source. That is wrong for activating mutations.
  The same model (vLLM 0.31.0, Qwen3.8-27B AWQ e3a70090, reasoning on) reads all 7,046 signed statements on co-mention links again. It does not see
  the earlier sign. It returns the state of the source gene and the change of the target; `code/sign_basis.py` derives the sign. Only statements
  that rest on a mutation can change. Loss-of-function mutation: reversed. Activating mutation: not reversed. New function of the mutant: no sign.
  Function not stated: no sign. Others, unclear and invalid answers keep the earlier sign. Then the two-thirds rule and the OmniPath test as before.
  Reported: statements and edges that rest on a mutation, all edge changes, agreement on the new eligible set and on the edges eligible both times.
  Variants: no mutation statement signed; function not stated reversed (old rule); unclear answers without a sign.
  Added benchmark, because most effects are activating: share of the reference that is activating, and 10,000 shuffles of our signs. No pass rule;
  if the agreement or the reading changes, the corrected signs replace the main result. H34a to H34c are repeated with the corrected signs.
- **H37 (composition).** Frozen lists of rounds 30 and 31, GSE9891 and TCGA-OV. Immune and stromal scores as in ESTIMATE 1.0.13, from expression that is not
  scaled per gene (GSE9891 RMA; TCGA RSEM). All genes of the cohort's frozen lists (with matched controls) are removed from the signatures and
  from the ranked genes first. Each gene is regressed on both scores (linear), and |r| is taken between residuals. The regression is fitted again in each of 2,000
  patient resamples. Pass per cohort: 95% CI of the difference (neighbours minus attention) above 0 and Holm p < .05 over the two cohorts.
  Secondary, no pass rule: one score at a time, full signatures, TCGA with purity, the matched comparison (genes resampled), and |r| of
  CD8A-CXCL13 and CENPA-MELK. Checks before use: the package's own example, and the published TCGA-OV scores of MD Anderson.
- **Human audit, scoring rule** (no row is judged yet). The unit is the statement: 50 rows, one random statement of each of 50 random edges. Precision = rows where the
  reviewer sees a stated effect between the two genes, over 50; then the same direction, and the same direction and sign over rows with a signed answer.
  Wilson 95% CI. "Unclear" counts as not correct. Rejected units: share with a stated effect, for each of the two groups (25 each); this is a miss rate
  within that group, not a recall of the corpus. Two reviewers judge alone; Cohen's kappa and raw agreement come first, then they settle differences.

### Round 34 amendment (2026-12-26, during the label run of H36; 107 answers existed, only their counts per state were seen, no sign was derived)
The full reading needs about 2.4 hours. A sign can rest on a mutation only if the sentence names an altered gene. The model therefore reads all 937 signed
statements whose sentence has a word of a wide list (`WORDS` in `code/sign_basis.py`) and 600 random statements of the other 6,109. The 600 check the list:
a mutation-based statement there is a miss, and we report the count. Statements that are not read keep the earlier sign. MedVision was stopped for the run.

### Round 34, audit reviewers (2026-12-26, no row is judged; decided by Nafiz)
The two independent reviewers are Nafiz and Dr. Suryavanshi, who offered to help. Dr. Mohandas settles the differences after kappa is computed. The sample does not change.

### Round 34, audit page (2026-12-27, no row is judged)
The reviewers enter their answers on a page, https://nafiz43.github.io/OVC-Analysis/audit/ (branch `master`, folder `audit/`), made from the same blinded
100 rows. The sample, the columns and the scoring rule do not change. The page adds the definitions of the extraction prompt (what counts as an effect,
reversal of the sign for a loss, evidence classes) and one rule: judge the sentence alone; if it states more than one effect, record the clearest one and put
the others in the note. We read the notes when a sentence states both directions. Answers stay in the browser of the reviewer; each reviewer exports a CSV file.

### Round 34 results (2026-12-26)
- **H37 PASS in both cohorts, but most of the difference is gone.** GSE9891 (246 tumours): 0.151 vs 0.110, difference 0.041 (95% CI 0.022 to 0.053, Holm p .001);
  unadjusted 0.117. TCGA-OV (301; one tumour has no RSEM values): 0.117 vs 0.100, 0.016 (0.004 to 0.027, Holm p .005); unadjusted 0.061. The immune score does most of it.
  With purity: 0.016 (0.004 to 0.026). Matched comparison after adjustment: 0.040 (-0.039 to 0.131) and -0.004 (-0.095 to 0.105), both inconclusive.
  CD8A-CXCL13 |r| 0.76 -> 0.42; CENPA-MELK 0.67 -> 0.69. Checks: package example equal to 1e-11; published TCGA scores r .999 and .998 (259 tumours).
- **H36.** 104 of 7,046 signed statements (1.5%) on 80 edges rest on a mutation: 41 loss of function, 13 activating, 4 new function, 46 not stated. None in the 600
  check statements. 18 invalid and 13 unclear answers. New signs: 415 of 458 agree (90.6%; before 416 of 460); 456 edges eligible both times: 415 before, 414 after.
  19 edges change category. No mutation statement signed: 408 of 449. Not stated reversed: 414 of 459. Always "activates": 365 of 460 (79.3%); shuffled signs 66%; kappa 0.71 -> 0.72.
  H34 with new signs: a 0.112 vs 0.049 (Holm p 1.6e-9), b +0.005 vs -0.005 (Holm p 3.0e-4), c 0.197 vs 0.258 (fail, as before). The reading does not change, so the main signs stay.
  Of 13 activating statements the first extraction had the right sign for 11: the model had mostly not followed the too broad instruction.

## Round 35: existing links after adjustment, and repeats with the corrected code (written 2026-12-26, before any run)
Post-review. We know the results of all earlier rounds.
- **H38a, H38b (new).** The tests of H30 and H30b on residuals after adjustment for immune and stromal scores, as in H37. TCGA-OV tumours with RSEM values.
  The scores use no gene of the network (65 stromal and 71 immune genes stay for the full network, 103 and 104 without TCGA articles). 1,000 rewired networks, 5 swaps per link.
  Pass: mean |r| of the links above the rewired networks, Holm p < .05 over the two. Secondary: full signatures.
- **Repeats, same rules, corrected code.** PRs #24, #25, #31 and #33 corrected the bootstrap (ties; weight at the border of the top 100), the sign and direction tests
  (gene-label shuffles, because effects share genes) and H7cr (the 1,500 genes are chosen inside each training fold). Run again: H27 and H28 with the 10-gene and strip
  variants, H29, H35 with experiment statements only, H34a to H34c with the original signs and the signs of H36 (10,000 shuffles), H7cr. The new values replace the old ones
  in the paper, also when a status changes.

### Round 35 results (2026-12-26, sugaree)
- **H38a PASS, H38b PASS.** TCGA-OV, 301 tumours, adjusted for both scores. All articles: links 0.183 vs rewired 0.104, difference 0.079 (unadjusted in the same
  tumours: 0.253 vs 0.140, 0.114). Without TCGA articles: 0.161 vs 0.099, 0.062 (unadjusted 0.215 vs 0.127, 0.088). p .001 each, Holm .002. Full signatures: 0.178 vs 0.103, 0.160 vs 0.099.
  Existing links keep about 70% of the difference; the shortlist of H37 kept 35% and 27%.
- **Repeats.** H27 no change (CI 0.017 to 0.037). **H28 still FAILS**, CI -1 to 61 (was 64), p .033. 10-gene variant: H27 no change. H29 and H35 no change.
  **H7cr PASS** with genes chosen inside each fold: rings 0.821, random 0.794, connectivity-matched 0.801 (p 2.2e-61); was 0.814, 0.793, 0.799.
  The strip variant was not run again; the paper does not report its interval.
- **H34 with gene-label shuffles, original signs** (10,000): a p 0.0001 (Holm 0.0003), pass True; b p 0.0002 (Holm 0.0004), pass True; c fails as before.
- **H34 with gene-label shuffles, signs of H36** (10,000): a p 0.0001 (Holm 0.0003), pass True; b p 0.0004 (Holm 0.0008), pass True; c fails as before.
