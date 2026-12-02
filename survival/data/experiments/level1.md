# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-01 · plan hash e03952d06066 · 299 patients · clinical-only C = 0.622 (unpenalized Cox) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median    gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.6109       0.6163 -0.0054           -0.0107 0.858283 0.970060              2 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.6191       0.6163  0.0029           -0.0024 0.301397 0.904192              4 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.6166       0.6163  0.0004           -0.0050 0.485030 0.970060              3 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.6150       0.6163 -0.0012           -0.0065 0.586826      NaN              3 False    False
```



**Passed: 0 of 3.**
