"""The cohort fingerprint changes with any input: python3 test_null_cache.py"""
import copy

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from survival_cv import Cohort

co = Cohort.__new__(Cohort)      # no data files needed
co.target, co.omic_names, co.pts = "os", ["mRNA"], pd.Index(["P1", "P2", "P3", "P4", "P5"])
co.y = np.array([(True, 1.0), (False, 2.0), (True, 3.0), (True, 4.0), (False, 5.0)], dtype=[("e", "?"), ("t", "<f8")])
co.omics, co.clin = [(pd.DataFrame({"A": [1.0, 2, 3, 4, np.nan]}, index=co.pts), "mRNA")], pd.DataFrame({"age": [1.0] * 5})
co.folds = [list(KFold(5, shuffle=True, random_state=0).split(co.pts))]
base = co.fingerprint()
assert copy.deepcopy(co).fingerprint() == base


def changed(edit):
    c = copy.deepcopy(co); edit(c)
    return c.fingerprint() != base


assert changed(lambda c: c.y["t"].__setitem__(0, 9)) and changed(lambda c: c.y["e"].__setitem__(0, False))
assert changed(lambda c: c.omics[0][0].__setitem__("A", 0.0)) and changed(lambda c: c.omics[0][0].rename(columns={"A": "B"}, inplace=True))
assert changed(lambda c: c.clin.__setitem__("age", 2.0)) and changed(lambda c: setattr(c, "pts", c.pts[::-1]))
assert changed(lambda c: setattr(c, "folds", [list(KFold(5, shuffle=True, random_state=1).split(c.pts))]))
print("ok")
