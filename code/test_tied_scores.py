"""Bootstrap AUC and AP agree with scikit-learn when scores tie: python3 test_tied_scores.py"""
import subprocess, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from forward_test import ap_hits
from shortlist_support import auc_ap

rng = np.random.default_rng(0)
for levels in (1, 3, 20, 10 ** 6):
    y, w, s = rng.integers(0, 2, 400), rng.integers(0, 4, 400).astype(float), rng.integers(0, levels, 400).astype(float)
    o = np.argsort(-s)
    auc, ap = auc_ap(y[o], w[o], s[o])
    want = average_precision_score(y, s, sample_weight=w)
    assert abs(auc - roc_auc_score(y, s, sample_weight=w)) < 1e-9 and abs(ap - want) < 1e-9
    assert abs(ap_hits(y[o], w[o], s[o])[0] - want) < 1e-9
subprocess.run([sys.executable, str(Path(__file__).with_name("shortlist_support.py")), "--help"], check=True, stdout=subprocess.DEVNULL)   # runs its start check
print("ok")
