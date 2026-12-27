"""Gene-label shuffles keep the error rate when edges share a hub gene: python3 test_edge_dependence.py"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from causal_edge_expression import cross, network_tests

G = [f"G{k}" for k in range(60)]


def data(rng):
    f = rng.normal(size=(80, 1))
    X = rng.normal(size=(80, 60)) + f * abs(rng.normal(size=60))     # a shared factor makes the edges of a hub move together
    return pd.DataFrame(X, columns=G), pd.DataFrame(rng.normal(size=(80, 60)), columns=G)


def edges(rng):                                                  # two hubs: one activates, one inhibits; the signs mean nothing
    t = rng.permutation(np.arange(2, 60))
    return pd.DataFrame([("G0", G[k], "activates") for k in t[:29]] + [("G1", G[k], "inhibits") for k in t[29:]], columns=["source", "target", "sign"])


naive, shuffled = [], []
for seed in range(120):
    rng = np.random.default_rng(seed)
    (x, c), e = data(rng), edges(rng)
    r = np.array([x[a].corr(x[b]) for a, b in zip(e.source, e.target)])
    naive.append(mannwhitneyu(r[:29], r[29:], alternative="greater").pvalue < 0.05)
    shuffled.append(network_tests(e, x, c, 0.5, 199, seed)[0][2] < 0.05)
assert np.mean(naive) > 0.15 and np.mean(shuffled) < 0.11, (np.mean(naive), np.mean(shuffled))

rng = np.random.default_rng(1)                                   # a real effect is still found
x, c = data(rng)
e = pd.DataFrame([(G[k], G[k + 1], "activates" if k % 4 else "inhibits") for k in range(0, 60, 2)], columns=["source", "target", "sign"])
for a, b, s in zip(e.source, e.target, e.sign):
    x[b] = (1 if s == "activates" else -1) * (x[a] + c[a]) + 0.5 * rng.normal(size=80)
(n, _, p_sign), (_, p_dir) = network_tests(pd.concat([e, e.rename(columns={"source": "target", "target": "source"})]), x, c, 0.5, 999, 0)
assert n == len(e) and p_sign < 0.01
assert network_tests(e, x, c, 0.5, 999, 0)[1][1] < 0.01
two = pd.DataFrame({"a": [1, 2, np.nan, np.nan], "b": [1, 2, np.nan, np.nan]})
assert np.allclose(cross(two, two), 1)
both = pd.concat([e.assign(sign="activates"), e.assign(sign="inhibits")])      # every pair has both signs
(n, _, p_sign), _ = network_tests(both, x, c, 0.5, 9, 0)
assert n == 0 and p_sign == 1
print("ok: false positives", np.mean(naive), "with independent edges,", np.mean(shuffled), "with gene shuffles")
