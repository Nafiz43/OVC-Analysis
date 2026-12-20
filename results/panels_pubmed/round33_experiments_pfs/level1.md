# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-19 · plan hash e03952d06066 · target pfs · 295 patients · clinical-only score = 0.554 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median    gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.5419       0.5419  0.0000           -0.0124 0.499002 0.802395              3 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.5451       0.5419  0.0033           -0.0092 0.391218 0.802395              3 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.5507       0.5419  0.0089           -0.0036 0.267465 0.802395              3 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.5392       0.5419 -0.0026           -0.0151 0.576846      NaN              3 False    False
```



**Passed: 0 of 3.**
