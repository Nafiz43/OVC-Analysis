# Level 3: For the Level 2 winner: which tier carries the signal, how many genes, do the seeds matter?

Run 2026-12-19 · plan hash e03952d06066 · target subtype · 290 patients · clinical-only score = 0.580 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01, 'seed_percentile': 95} · correction bh.

```
family   metric     unit  min_articles context     seeds  per_tier     tiers  n_genes      C  null_median   gain  gain_vs_clinical        p        q  repeats_above  pass  advance
  hubs pagerank sentence             4     any     fixed        10       [1]       10 0.8934       0.7533 0.1401            0.3130 0.003992 0.004562              5  True    False
  hubs pagerank sentence             4     any     fixed        10       [2]       10 0.9031       0.7533 0.1499            0.3227 0.003992 0.004562              5  True    False
  hubs pagerank sentence             4     any     fixed        10       [3]       10 0.8958       0.7533 0.1425            0.3154 0.003992 0.004562              5  True    False
  hubs pagerank sentence             4     any     fixed         5 [1, 2, 3]       15 0.8663       0.7882 0.0782            0.2860 0.027944 0.027944              5  True    False
  hubs pagerank sentence             4     any     fixed        10 [1, 2, 3]       30 0.9410       0.8410 0.1000            0.3606 0.001996 0.003992              5  True    False
  hubs pagerank sentence             4     any     fixed        20 [1, 2, 3]       60 0.9449       0.8816 0.0633            0.3645 0.001996 0.003992              5  True    False
  hubs pagerank sentence             4     any     fixed        10 [1, 2, 3]       30 0.9410       0.8410 0.1000            0.3606 0.001996 0.003992              5  True    False
  hubs pagerank sentence             4     any       top        10 [1, 2, 3]       30 0.9207       0.8410 0.0797            0.3403 0.001996 0.003992              5  True    False
  hubs pagerank sentence             4     any  random:0        10 [1, 2, 3]       30 0.9138       0.8410 0.0728            0.3334 0.005988      NaN              5 False    False
  hubs pagerank sentence             4     any  random:1        10 [1, 2, 3]       30 0.9332       0.8410 0.0922            0.3528 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any  random:2        10 [1, 2, 3]       30 0.8983       0.8410 0.0574            0.3179 0.019960      NaN              5 False    False
  hubs pagerank sentence             4     any  random:3        10 [1, 2, 3]       30 0.8979       0.8410 0.0570            0.3175 0.019960      NaN              5 False    False
  hubs pagerank sentence             4     any  random:4        10 [1, 2, 3]       30 0.8647       0.8410 0.0238            0.2843 0.263473      NaN              5 False    False
  hubs pagerank sentence             4     any  random:5        10 [1, 2, 3]       30 0.9113       0.8410 0.0704            0.3309 0.007984      NaN              5 False    False
  hubs pagerank sentence             4     any  random:6        10 [1, 2, 3]       30 0.9171       0.8410 0.0761            0.3367 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any  random:7        10 [1, 2, 3]       30 0.8809       0.8410 0.0399            0.3005 0.109780      NaN              5 False    False
  hubs pagerank sentence             4     any  random:8        10 [1, 2, 3]       30 0.9134       0.8410 0.0725            0.3331 0.005988      NaN              5 False    False
  hubs pagerank sentence             4     any  random:9        10 [1, 2, 3]       30 0.9180       0.8410 0.0770            0.3376 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any random:10        10 [1, 2, 3]       30 0.8711       0.8410 0.0301            0.2907 0.175649      NaN              5 False    False
  hubs pagerank sentence             4     any random:11        10 [1, 2, 3]       30 0.9306       0.8410 0.0896            0.3502 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any random:12        10 [1, 2, 3]       30 0.9354       0.8410 0.0945            0.3550 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any random:13        10 [1, 2, 3]       30 0.8901       0.8410 0.0491            0.3097 0.051896      NaN              5 False    False
  hubs pagerank sentence             4     any random:14        10 [1, 2, 3]       30 0.9232       0.8410 0.0822            0.3428 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any random:15        10 [1, 2, 3]       30 0.9406       0.8410 0.0996            0.3602 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any random:16        10 [1, 2, 3]       30 0.9278       0.8410 0.0868            0.3474 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any random:17        10 [1, 2, 3]       30 0.9087       0.8410 0.0678            0.3283 0.007984      NaN              5 False    False
  hubs pagerank sentence             4     any random:18        10 [1, 2, 3]       30 0.9280       0.8410 0.0871            0.3476 0.001996      NaN              5 False    False
  hubs pagerank sentence             4     any random:19        10 [1, 2, 3]       30 0.9224       0.8410 0.0814            0.3420 0.001996      NaN              5 False    False
```

- Seeds 'fixed': C beats 100% of 20 random seed sets (seeds matter).
- Seeds 'top': C beats 60% of 20 random seed sets (no evidence that the seeds matter).
- Gradient T1->T3: slope +0.0012 C per tier; p(closer tiers predict better) = 0.515.

**Passed: 8 of 8.**
