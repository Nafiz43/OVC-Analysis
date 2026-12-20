# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-19 · plan hash e03952d06066 · target platinum · 148 patients · clinical-only score = 0.594 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median    gain  gain_vs_clinical        p       q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.5572       0.5645 -0.0073           -0.0367 0.690619 1.00000              3 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.5501       0.5645 -0.0144           -0.0438 0.832335 1.00000              1 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.5784       0.5645  0.0139           -0.0155 0.161677 0.48503              3 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.5588       0.5645 -0.0057           -0.0352 0.646707     NaN              1 False    False
```



**Passed: 0 of 3.**
