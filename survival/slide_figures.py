"""H&E figures for the results page: one thumbnail per subtype and a tile heat map of one gene.

    python slide_figures.py --svs DIR --feats DIR [--gene FAP] [--out ../nets/img]

Patient per subtype: the highest out-of-fold S1 probability for the true class (data/slides/s1_oof.csv).
Heat map: RidgeCV from the mean tile feature to the gene's z-scored mRNA, fit on the other 289
patients (the shown patient is left out), then applied to each tile feature of the shown slide.
The colour is the predicted value averaged over nearby tiles (Gaussian, sigma 1.5 tiles), scaled from
the 5th to the 95th percentile of that slide.
"""
import argparse
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data"
ap = argparse.ArgumentParser()
ap.add_argument("--svs", type=Path, required=True)
ap.add_argument("--feats", type=Path, required=True)
ap.add_argument("--gene", default="FAP")
ap.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "nets" / "img")
ap.add_argument("--width", type=int, default=900)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

s1 = pd.read_csv(DATA / "slides" / "s1_oof.csv", index_col=0)
sub = pd.read_csv(DATA / "targets_ov_tcga.csv").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID").subtype.reindex(s1.index)
p_true = pd.Series([s1.loc[i, sub[i]] for i in s1.index], index=s1.index)
pick = p_true.groupby(sub).idxmax()

m = pd.read_csv(DATA / "mrna_ov_tcga.csv").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
g = pd.to_numeric(m.loc[:, ~m.columns.duplicated()][a.gene], errors="coerce").reindex(s1.index)
g = (g - g.mean()) / g.std()
F = {p: np.load(a.feats / f"{p}.npz") for p in s1.index}
M = np.stack([F[p]["feats"].astype(np.float32).mean(0) for p in s1.index])
LOW, HIGH = np.array([0.20, 0.35, 0.85]), np.array([1.0, 0.85, 0.10])   # blue (low) to yellow (high)
ramp = lambda t: np.column_stack([LOW + (HIGH - LOW) * t[:, None], np.ones(len(t))])
svs = {f.name[:12]: f for f in a.svs.glob("*.svs")}

for name, p in pick.items():
    tr = s1.index != p
    sc = StandardScaler().fit(M[tr])
    reg = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(sc.transform(M[tr]), g[tr])
    tiles, xy = F[p]["feats"].astype(np.float32), F[p]["coords"]
    v = reg.predict(sc.transform(tiles))
    sl = openslide.OpenSlide(str(svs[p]))
    W, H = sl.dimensions
    th = sl.get_thumbnail((a.width, a.width * H // W)).convert("RGB")
    k = th.width / W
    step = max(1, int(round(np.median(np.diff(np.unique(xy[:, 0]))) * k)))   # tile side in thumbnail px
    val, msk = np.zeros((th.height, th.width), np.float32), np.zeros((th.height, th.width), np.float32)
    for (x, y), t in zip(xy, v):
        x0, y0 = int(x * k), int(y * k)
        val[y0:y0 + step, x0:x0 + step], msk[y0:y0 + step, x0:x0 + step] = t, 1
    sm = gaussian_filter(val, 1.5 * step) / np.maximum(gaussian_filter(msk, 1.5 * step), 1e-6)   # mean over nearby tiles
    lo, hi = np.percentile(sm[msk > 0], [5, 95])
    rgb = ramp(np.clip((sm.ravel() - lo) / (hi - lo + 1e-9), 0, 1))[:, :3].reshape(th.height, th.width, 3)
    heat = np.concatenate([rgb, msk[..., None]], -1)
    base = np.asarray(th, np.float32) / 255
    alpha = heat[..., 3:] * 0.6
    over = Image.fromarray((255 * (base * (1 - alpha) + heat[..., :3] * alpha)).astype(np.uint8))
    stem = f"he_{name.lower()}"
    th.save(a.out / f"{stem}.jpg", quality=85)
    over.save(a.out / f"{stem}_{a.gene}.jpg", quality=85)
    print(f"{name}: {p}, S1 p(true) {p_true[p]:.3f}, {len(tiles)} tiles, measured {a.gene} z {g[p]:+.2f}, "
          f"predicted slide mean {reg.predict(sc.transform(M[s1.index == p]))[0]:+.2f}")
