# Level 1: Do literature genes add anything to the clinical model?

Run 2026-12-19 · plan hash e03952d06066 · target subtype · 290 patients · clinical-only score = 0.580 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction holm.

```
   family      metric     unit  min_articles context seeds  per_tier     tiers  n_genes      C  null_median   gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity    strength sentence             2     any fixed        10 [1, 2, 3]       30 0.8929        0.841 0.0520            0.3125 0.033932 0.033932              5  True    False
     hubs    pagerank sentence             2     any fixed        10 [1, 2, 3]       30 0.9158        0.841 0.0749            0.3355 0.005988 0.017964              5  True    False
  bridges betweenness sentence             2     any fixed        10 [1, 2, 3]       30 0.9020        0.841 0.0610            0.3216 0.009980 0.019960              5  True    False
  control      random sentence             2     any fixed        10 [1, 2, 3]       30 0.8772        0.841 0.0362            0.2968 0.139721      NaN              5 False    False
```



**Passed: 3 of 3.**
