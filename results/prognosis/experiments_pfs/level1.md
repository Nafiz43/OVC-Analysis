# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-01 · plan hash e03952d06066 · target pfs · 295 patients · clinical-only score = 0.554 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median    gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.5408       0.5419 -0.0011           -0.0136 0.534930 0.726547              3 False    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.5467       0.5419  0.0048           -0.0077 0.363273 0.726547              4 False    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.5520       0.5419  0.0101           -0.0024 0.235529 0.706587              3 False    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.5461       0.5419  0.0043           -0.0082 0.377246      NaN              3 False    False
```



**Passed: 0 of 3.**
