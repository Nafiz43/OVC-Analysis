# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-19 · plan hash e03952d06066 · target dss · 272 patients · clinical-only score = 0.622 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median    gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.6207       0.6092  0.0115           -0.0013 0.043912 0.131737              5 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.6108       0.6092  0.0016           -0.0112 0.387226 0.387226              2 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.6182       0.6092  0.0090           -0.0038 0.065868 0.131737              3 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.6003       0.6092 -0.0089           -0.0216 0.904192      NaN              1 False    False
```



**Passed: 0 of 3.**
