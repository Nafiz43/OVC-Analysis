# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-01 · plan hash e03952d06066 · target subtype · 290 patients · clinical-only score = 0.580 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median   gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.8840        0.841 0.0430            0.3036 0.081836 0.081836              5 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.9231        0.841 0.0821            0.3427 0.001996 0.005988              5 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.9078        0.841 0.0669            0.3274 0.007984 0.015968              5 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.9078        0.841 0.0669            0.3274 0.007984      NaN              5 False    False
```

- WARNING: the control (random ranking) also beats random genes, so a pass is not specific to the ranking.

**Passed: 0 of 3.**
