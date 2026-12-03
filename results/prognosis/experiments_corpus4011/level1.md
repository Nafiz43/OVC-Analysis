# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-01 · plan hash e03952d06066 · 299 patients · clinical-only C = 0.622 (unpenalized Cox) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median    gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.6159       0.6163 -0.0003           -0.0056 0.538922 0.538922              3 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.6242       0.6163  0.0079            0.0026 0.095808 0.287425              4 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.6200       0.6163  0.0038           -0.0015 0.261477 0.522954              4 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.6158       0.6163 -0.0005           -0.0058 0.544910      NaN              3 False    False
```



**Passed: 0 of 3.**
