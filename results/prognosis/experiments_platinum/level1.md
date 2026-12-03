# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-01 · plan hash e03952d06066 · target platinum · 148 patients · clinical-only score = 0.594 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median    gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.5638       0.5645 -0.0007           -0.0301 0.508982 0.826347              3 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.5678       0.5645  0.0033           -0.0261 0.413174 0.826347              3 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.5767       0.5645  0.0122           -0.0172 0.187625 0.562874              3 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.5475       0.5645 -0.0170           -0.0464 0.882236      NaN              1 False    False
```



**Passed: 0 of 3.**
