# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-01 · plan hash e03952d06066 · target dss · 272 patients · clinical-only score = 0.622 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median    gain  gain_vs_clinical        p   q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.5963       0.6092 -0.0129           -0.0257 0.976048 1.0              1 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.5999       0.6092 -0.0092           -0.0220 0.910180 1.0              1 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.5921       0.6092 -0.0170           -0.0298 0.990020 1.0              1 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.6081       0.6092 -0.0011           -0.0138 0.578842 NaN              2 False    False
```



**Passed: 0 of 3.**
