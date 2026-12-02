"""Tile each slide and encode the tiles with Phikon-v2 (open pathology foundation model).

    python slide_features.py --svs DIR --out DIR [--max-tiles 4000]

Tiles: 224 px at about 0.5 um/px, tissue only (thumbnail saturation mask; a tile is kept when at
least half of it is tissue), at most --max-tiles per slide (random, seed 0).
Output: <out>/<PATIENT_ID>.npz with feats (n x 1024, float16, CLS token) and coords (level-0 x, y).
Slides that already have an output are skipped, so a stopped run can continue.
"""
import argparse
from pathlib import Path

import numpy as np
import openslide
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def tile_grid(slide, max_tiles, mpp_target=0.5, size=224):
    mpp = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X, 0) or 0)
    if not mpp:   # no MPP: use the objective power (20x ~ 0.5 um/px)
        mpp = 10 / float(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, 20))
    step = int(round(size * mpp_target / mpp))             # tile side in level-0 pixels
    W, H = slide.dimensions
    thumb = np.asarray(slide.get_thumbnail((W // 32, H // 32)).convert("HSV"))
    sx, sy = thumb.shape[1] / W, thumb.shape[0] / H
    tissue = (thumb[..., 1] > 20) & (thumb[..., 2] > 30)    # saturated, not black
    xy = [(x, y) for y in range(0, H - step, step) for x in range(0, W - step, step)
          if tissue[int(y * sy):int((y + step) * sy) + 1, int(x * sx):int((x + step) * sx) + 1].mean() >= 0.5]
    xy = np.array(xy, dtype=np.int64).reshape(-1, 2)
    if len(xy) > max_tiles:
        xy = xy[np.sort(np.random.default_rng(0).choice(len(xy), max_tiles, replace=False))]
    return xy, step


class Tiles(Dataset):
    def __init__(self, path, xy, step, size=224):
        self.path, self.xy, self.step, self.size, self.slide = path, xy, step, size, None

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, i):
        if self.slide is None:
            self.slide = openslide.OpenSlide(self.path)
        lvl = self.slide.get_best_level_for_downsample(self.step / self.size)
        ds = self.slide.level_downsamples[lvl]
        n = int(np.ceil(self.step / ds))
        im = self.slide.read_region(tuple(int(v) for v in self.xy[i]), lvl, (n, n)).convert("RGB")
        a = (np.asarray(im.resize((self.size, self.size), Image.BILINEAR)) / 255 - MEAN) / STD
        return torch.from_numpy(a.transpose(2, 0, 1)).float()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--svs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tiles", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained("owkin/phikon-v2").cuda().eval().half()
    for f in sorted(a.svs.glob("*.svs")):
        out = a.out / f"{f.name[:12]}.npz"
        if out.exists():
            continue
        xy, step = tile_grid(openslide.OpenSlide(f), a.max_tiles)
        feats = []
        with torch.no_grad():
            for x in DataLoader(Tiles(str(f), xy, step), batch_size=256, num_workers=a.workers):
                feats.append(model(pixel_values=x.cuda().half()).last_hidden_state[:, 0].cpu().numpy())
        np.savez(out, feats=np.concatenate(feats).astype(np.float16) if feats else np.zeros((0, 1024), np.float16), coords=xy)
        print(f"{f.name[:12]} {len(xy)} tiles", flush=True)


if __name__ == "__main__":
    main()
