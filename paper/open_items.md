# Open items before journal submission

## Priority analyses

1. **Assess tissue composition for S6.** Prespecify ESTIMATE stromal and immune scores or independent histology-based composition estimates. Avoid circularity from target genes included in an expression-based score. Fit adjustments within training folds and add raw expression abundance as a separate matching variable if the source data can be recovered.
2. **Replicate the slide comparison externally.** Check paired histology and RNA availability in CPTAC-OV. Phikon-v2's [pretraining manifest](https://arxiv.org/html/2409.09173v1) includes frozen TCGA-OV and CPTAC-OV slides. Check exact overlap or choose an encoder and cohort with documented separation before describing the analysis as independent. Prespecify uncertainty estimates that account for shared patients and correlated targets.
3. **Replicate the ring-panel comparison externally.** Use GSE9891 or another cohort with subtype labels. Prespecify a TCGA-to-external subtype mapping, analyse the effect of platform differences and select or exclude highly subtype-associated genes within development folds. Compare panel performance with patient-level uncertainty in addition to variability across draws.
4. **Repeat temporal validation across author groups.** Resolve publication years against stable identifiers and exclude cross-cutoff author groups. Train the link classifier on earlier historical transitions and evaluate it at a later cutoff with no refit on its labels. Assess performance under a gene-disjoint split if the intended use includes unseen genes.

## Claims and records that need confirmation

- **What the S6b result represents.** The handoff calls this evidence within a subtype and supplies a nominal P value. The research log specifies a descriptive comparison of pooled subtype-centred residuals based on cohort-wide means. The manuscript reports the two medians with that qualification. It does not claim independently validated prediction within each subtype.
- **What the original SD controls matched.** The round-eight log found little remaining SD variation after gene-wise standardisation. The manuscript calls H7b and S4 random-gene comparisons with limited SD adjustment. It retains the later connectivity and subtype controls.
- **Interpretation of slide correlations.** The implementation averages held-out predictions across repeats, then correlates those predictions with measured expression. The FAP examples have no spatial ground truth. Supplementary Table S1 reports the top saved gene correlations as a ranked list.
- **Temporal and rewiring plots.** Only the primary temporal interval and summary statistics for the rewired graphs were preserved. Figure 3 gives point estimates at other cutoffs. Figure 4A shows the recorded summaries. The full-pool subtype CSV corresponds to the later H7d draws, so Figure 4 uses those saved scores while the original H7 comparison remains in the text.
- **Early prognosis.** The log omits the historic RQ1 C-index range and cohort denominator, so those values remain out of the manuscript. The H1 candidate and positive counts now appear in the article and number audit, with the derivation from saved precision and lift.
- **Multiplicity language.** The log records a conservative multiplicity bound for the completed H1 and H2 comparisons and a Holm rule for the later exploratory family. The manuscript provides nominal P values and the recorded decisions. The H3 gate failed before any configuration could advance, and a full cross-target adjusted vector is not available in the saved records.
- **Corpus provenance.** The analysis repository does not record the search sources, query strings, dates or inclusion rules, and it lacks the acquisition manifest and duplicate-removal ledger. The manuscript now documents the verified preprocessing rules. The author records or original processing ledger are needed for retrieval methods and counts removed by rule.
- **AI-use statement (Nafiz to confirm).** The review asked to keep a disclosure; the Methods subsection "Study data" now names ChatGPT and Claude and what they helped with. Confirm the wording against the target journal's policy before submission.
- **Paper front matter.** The authors and affiliations are supplied in the agreed order. Confirm the corresponding author and email, ethics determination and consent statement for the archived data, individual contributions, funding, and competing interests. Decide after draft review whether to wait for the external cohorts. The initial LaTeX layout follows the journal’s Article structure. See the [content types](https://www.nature.com/npjdigitalmed/submission-guidelines/content-types) and [author guide](https://www.nature.com/npjdigitalmed/for-authors-and-referees/guide-to-authors).

- **Tier figure.** The supplied radial figure is included as Figure 2. Adjust overlapping labels near the top and top right before submission. The public explorer provides readable labels and search for the same network.

## Simplified Technical English review

The manuscript uses declarative Methods prose to describe completed analyses. Technical terms such as “receiver operating characteristic curve,” “degree-preserving rewiring,” “text-mining channel” and “attention-based multiple instance learning” retain their established forms. These sentences retain a passive or reduced passive construction to describe a data condition without assigning an undocumented actor.

- Results, network settings. “The corpus contained 4,011 articles, of which 3,902 had an assigned publication year.”
- Discussion, publication-year limitation. “Sixth, publication years inferred from file names may be wrong, and the available records do not establish the coverage of the underlying article search.”
- Methods, workflow caption. “Hypotheses and decision rules were recorded in the research log before each analysis run.”

## Builds

From `paper/`, run `tectonic main.tex` and `tectonic supplement.tex`. The supplement includes the archived explorer screenshot and the publication copy of the research log.
