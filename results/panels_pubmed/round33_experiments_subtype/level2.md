# Level 2: Inside each passing family: which metric and which network?

Run 2026-12-19 · plan hash e03952d06066 · target subtype · 290 patients · clinical-only score = 0.580 (unpenalized) · 500 null panels per size · gate {'min_gain': 0.02, 'max_q': 0.1, 'min_repeats': 4, 'min_gain_vs_clinical': 0.01} · correction bh.

```
   family       metric      unit  min_articles  context seeds  per_tier     tiers  n_genes      C  null_median   gain  gain_vs_clinical        p        q  repeats_above  pass  advance
proximity     strength  sentence             2      any fixed        10 [1, 2, 3]       30 0.8929        0.841 0.0520            0.3125 0.033932 0.037442              5  True    False
proximity     strength  sentence             2 survival fixed        10 [1, 2, 3]       30 0.9120        0.841 0.0711            0.3316 0.005988 0.010645              5  True    False
proximity     strength  sentence             4      any fixed        10 [1, 2, 3]       30 0.9323        0.841 0.0913            0.3519 0.001996 0.004913              5  True    False
proximity     strength  sentence             4 survival fixed        10 [1, 2, 3]       30 0.9052        0.841 0.0642            0.3248 0.009980 0.013307              5  True    False
proximity     strength paragraph             2      any fixed        10 [1, 2, 3]       30 0.8929        0.841 0.0520            0.3125 0.033932 0.037442              5  True    False
proximity     strength paragraph             2 survival fixed        10 [1, 2, 3]       30 0.9120        0.841 0.0711            0.3316 0.005988 0.010645              5  True    False
proximity     strength paragraph             4      any fixed        10 [1, 2, 3]       30 0.9323        0.841 0.0913            0.3519 0.001996 0.004913              5  True    False
proximity     strength paragraph             4 survival fixed        10 [1, 2, 3]       30 0.9052        0.841 0.0642            0.3248 0.009980 0.013307              5  True    False
proximity    in-degree  sentence             2      any fixed        10 [1, 2, 3]       30 0.9120        0.841 0.0710            0.3316 0.005988 0.010645              5  True    False
proximity    in-degree  sentence             2 survival fixed        10 [1, 2, 3]       30 0.8943        0.841 0.0533            0.3139 0.029940 0.034217              5  True    False
proximity    in-degree  sentence             4      any fixed        10 [1, 2, 3]       30 0.9353        0.841 0.0943            0.3549 0.001996 0.004913              5  True    False
proximity    in-degree  sentence             4 survival fixed        10 [1, 2, 3]       30 0.9012        0.841 0.0602            0.3208 0.011976 0.015329              5  True    False
proximity    in-degree paragraph             2      any fixed        10 [1, 2, 3]       30 0.9120        0.841 0.0710            0.3316 0.005988 0.010645              5  True    False
proximity    in-degree paragraph             2 survival fixed        10 [1, 2, 3]       30 0.8943        0.841 0.0533            0.3139 0.029940 0.034217              5  True    False
proximity    in-degree paragraph             4      any fixed        10 [1, 2, 3]       30 0.9353        0.841 0.0943            0.3549 0.001996 0.004913              5  True    False
proximity    in-degree paragraph             4 survival fixed        10 [1, 2, 3]       30 0.9012        0.841 0.0602            0.3208 0.011976 0.015329              5  True    False
     hubs       degree  sentence             2      any fixed        10 [1, 2, 3]       30 0.8906        0.841 0.0496            0.3102 0.047904 0.051098              5  True    False
     hubs       degree  sentence             2 survival fixed        10 [1, 2, 3]       30 0.9158        0.841 0.0749            0.3355 0.005988 0.010645              5  True    False
     hubs       degree  sentence             4      any fixed        10 [1, 2, 3]       30 0.9210        0.841 0.0800            0.3406 0.001996 0.004913              5  True    False
     hubs       degree  sentence             4 survival fixed        10 [1, 2, 3]       30 0.9181        0.841 0.0772            0.3377 0.001996 0.004913              5  True    False
     hubs       degree paragraph             2      any fixed        10 [1, 2, 3]       30 0.8906        0.841 0.0496            0.3102 0.047904 0.051098              5  True    False
     hubs       degree paragraph             2 survival fixed        10 [1, 2, 3]       30 0.9158        0.841 0.0749            0.3355 0.005988 0.010645              5  True    False
     hubs       degree paragraph             4      any fixed        10 [1, 2, 3]       30 0.9210        0.841 0.0800            0.3406 0.001996 0.004913              5  True    False
     hubs       degree paragraph             4 survival fixed        10 [1, 2, 3]       30 0.9181        0.841 0.0772            0.3377 0.001996 0.004913              5  True    False
     hubs     pagerank  sentence             2      any fixed        10 [1, 2, 3]       30 0.9158        0.841 0.0749            0.3355 0.005988 0.010645              5  True    False
     hubs     pagerank  sentence             2 survival fixed        10 [1, 2, 3]       30 0.8957        0.841 0.0547            0.3153 0.025948 0.030753              5  True    False
     hubs     pagerank  sentence             4      any fixed        10 [1, 2, 3]       30 0.9410        0.841 0.1000            0.3606 0.001996 0.004913              5  True     True
     hubs     pagerank  sentence             4 survival fixed        10 [1, 2, 3]       30 0.9236        0.841 0.0827            0.3432 0.001996 0.004913              5  True    False
     hubs     pagerank paragraph             2      any fixed        10 [1, 2, 3]       30 0.9158        0.841 0.0749            0.3355 0.005988 0.010645              5  True    False
     hubs     pagerank paragraph             2 survival fixed        10 [1, 2, 3]       30 0.8957        0.841 0.0547            0.3153 0.025948 0.030753              5  True    False
     hubs     pagerank paragraph             4      any fixed        10 [1, 2, 3]       30 0.9410        0.841 0.1000            0.3606 0.001996 0.004913              5  True    False
     hubs     pagerank paragraph             4 survival fixed        10 [1, 2, 3]       30 0.9236        0.841 0.0827            0.3432 0.001996 0.004913              5  True    False
     hubs  eigenvector  sentence             2      any fixed        10 [1, 2, 3]       30 0.8743        0.841 0.0333            0.2939 0.157685 0.162771              5 False    False
     hubs  eigenvector  sentence             2 survival fixed        10 [1, 2, 3]       30 0.8637        0.841 0.0227            0.2833 0.277445 0.277445              5 False    False
     hubs  eigenvector  sentence             4      any fixed        10 [1, 2, 3]       30 0.9275        0.841 0.0865            0.3471 0.001996 0.004913              5  True    False
     hubs  eigenvector  sentence             4 survival fixed        10 [1, 2, 3]       30 0.8957        0.841 0.0548            0.3153 0.025948 0.030753              5  True    False
     hubs  eigenvector paragraph             2      any fixed        10 [1, 2, 3]       30 0.8742        0.841 0.0333            0.2938 0.157685 0.162771              5 False    False
     hubs  eigenvector paragraph             2 survival fixed        10 [1, 2, 3]       30 0.8637        0.841 0.0228            0.2833 0.275449 0.277445              5 False    False
     hubs  eigenvector paragraph             4      any fixed        10 [1, 2, 3]       30 0.9275        0.841 0.0865            0.3471 0.001996 0.004913              5  True    False
     hubs  eigenvector paragraph             4 survival fixed        10 [1, 2, 3]       30 0.8957        0.841 0.0548            0.3153 0.025948 0.030753              5  True    False
  bridges  betweenness  sentence             2      any fixed        10 [1, 2, 3]       30 0.9020        0.841 0.0610            0.3216 0.009980 0.013307              5  True    False
  bridges  betweenness  sentence             2 survival fixed        10 [1, 2, 3]       30 0.9071        0.841 0.0661            0.3267 0.009980 0.013307              5  True    False
  bridges  betweenness  sentence             4      any fixed        10 [1, 2, 3]       30 0.9171        0.841 0.0761            0.3367 0.001996 0.004913              5  True    False
  bridges  betweenness  sentence             4 survival fixed        10 [1, 2, 3]       30 0.9153        0.841 0.0743            0.3349 0.005988 0.010645              5  True    False
  bridges  betweenness paragraph             2      any fixed        10 [1, 2, 3]       30 0.9020        0.841 0.0610            0.3216 0.009980 0.013307              5  True    False
  bridges  betweenness paragraph             2 survival fixed        10 [1, 2, 3]       30 0.9071        0.841 0.0661            0.3267 0.009980 0.013307              5  True    False
  bridges  betweenness paragraph             4      any fixed        10 [1, 2, 3]       30 0.9171        0.841 0.0761            0.3367 0.001996 0.004913              5  True    False
  bridges  betweenness paragraph             4 survival fixed        10 [1, 2, 3]       30 0.9153        0.841 0.0743            0.3349 0.005988 0.010645              5  True    False
  bridges   out-degree  sentence             2      any fixed        10 [1, 2, 3]       30 0.9113        0.841 0.0704            0.3309 0.007984 0.013307              5  True    False
  bridges   out-degree  sentence             2 survival fixed        10 [1, 2, 3]       30 0.9029        0.841 0.0619            0.3225 0.009980 0.013307              5  True    False
  bridges   out-degree  sentence             4      any fixed        10 [1, 2, 3]       30 0.9308        0.841 0.0898            0.3504 0.001996 0.004913              5  True    False
  bridges   out-degree  sentence             4 survival fixed        10 [1, 2, 3]       30 0.9216        0.841 0.0806            0.3412 0.001996 0.004913              5  True    False
  bridges   out-degree paragraph             2      any fixed        10 [1, 2, 3]       30 0.9113        0.841 0.0704            0.3309 0.007984 0.013307              5  True    False
  bridges   out-degree paragraph             2 survival fixed        10 [1, 2, 3]       30 0.9029        0.841 0.0619            0.3225 0.009980 0.013307              5  True    False
  bridges   out-degree paragraph             4      any fixed        10 [1, 2, 3]       30 0.9308        0.841 0.0898            0.3504 0.001996 0.004913              5  True    False
  bridges   out-degree paragraph             4 survival fixed        10 [1, 2, 3]       30 0.9216        0.841 0.0806            0.3412 0.001996 0.004913              5  True    False
  bridges out-strength  sentence             2      any fixed        10 [1, 2, 3]       30 0.9070        0.841 0.0660            0.3266 0.009980 0.013307              5  True    False
  bridges out-strength  sentence             2 survival fixed        10 [1, 2, 3]       30 0.9212        0.841 0.0803            0.3408 0.001996 0.004913              5  True    False
  bridges out-strength  sentence             4      any fixed        10 [1, 2, 3]       30 0.9224        0.841 0.0814            0.3420 0.001996 0.004913              5  True    False
  bridges out-strength  sentence             4 survival fixed        10 [1, 2, 3]       30 0.9216        0.841 0.0806            0.3412 0.001996 0.004913              5  True    False
  bridges out-strength paragraph             2      any fixed        10 [1, 2, 3]       30 0.9070        0.841 0.0660            0.3266 0.009980 0.013307              5  True    False
  bridges out-strength paragraph             2 survival fixed        10 [1, 2, 3]       30 0.9212        0.841 0.0803            0.3408 0.001996 0.004913              5  True    False
  bridges out-strength paragraph             4      any fixed        10 [1, 2, 3]       30 0.9224        0.841 0.0814            0.3420 0.001996 0.004913              5  True    False
  bridges out-strength paragraph             4 survival fixed        10 [1, 2, 3]       30 0.9216        0.841 0.0806            0.3412 0.001996 0.004913              5  True    False
```



**Passed: 60 of 64.**
