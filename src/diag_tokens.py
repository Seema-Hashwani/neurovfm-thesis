"""Diagnose why some scans keep few tokens after NeuroVFM's background filter. CPU only.

NeuroVFM marks a voxel as background if it is <= the scan's 10th-percentile intensity,
and drops a 4x16x16 patch if ANY voxel in it is background. When a scan has little empty
space around the head, the 10th percentile lands inside the head (e.g. dark CSF), and many
brain patches get dropped.

Usage:
    python diag_tokens.py --manifest manifest.csv --log embeddings/log.csv --out diag
Writes diag/token_diagnostics.csv and PNGs for the 4 lowest-token scans + 2 typical ones.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

from neurovfm.data.io import load_image
from neurovfm.data.preprocess import prepare_for_inference, tokenize_volume

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--log", default="embeddings/log.csv")
ap.add_argument("--out", default="diag")
ap.add_argument("--all", action="store_true", help="compute stats for every scan (about 5 min)")
a = ap.parse_args()
out = Path(a.out); out.mkdir(exist_ok=True)

m = pd.read_csv(a.manifest)
lg = pd.read_csv(a.log)[["image_id", "n_tokens"]]
m = m.merge(lg, on="image_id")
m["series"] = m.scan_path.map(lambda p: Path(p).parts[-4])   # e.g. MPR__GradWarp__B1_Correction__N3__Scaled

low = m.nsmallest(4, "n_tokens")
mid = m.iloc[(m.n_tokens - m.n_tokens.median()).abs().argsort()[:2]]
todo = m if a.all else pd.concat([low, mid])


def analyse(path):
    img = load_image(path, preprocess=True)
    raw = sitk.GetArrayFromImage(img).astype(np.float64)
    arrs, mask, _ = prepare_for_inference(img, mode="mri")
    vol = arrs[0]
    _, _, filtered = tokenize_volume(vol, mask, remove_background=False)   # 1 = dropped
    D, H, W = vol.shape
    grid = filtered.reshape(D // 4, H // 16, W // 16)
    stats = {
        "total_patches": int(filtered.size),
        "kept_patches": int((filtered == 0).sum()),
        "frac_zero_voxels": float((raw == 0).mean()),
        "p10_over_p99": float(np.percentile(raw, 10) / max(np.percentile(raw, 99), 1e-6)),
        "shape": vol.shape,
    }
    return stats, vol, mask, grid


rows = []
for r in tqdm(todo.itertuples(), total=len(todo)):
    s, vol, mask, grid = analyse(r.scan_path)
    rows.append({"image_id": r.image_id, "label": r.label, "series": r.series, "n_tokens": r.n_tokens, **s})
    if r.image_id in set(low.image_id) | set(mid.image_id):
        D = vol.shape[0]
        fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
        for k, d in enumerate([D // 3, D // 2, 2 * D // 3]):
            dropped = np.kron(grid[d // 4], np.ones((16, 16)))          # patch grid -> voxels
            ax[k].imshow(vol[d], cmap="gray")
            ax[k].imshow(np.ma.masked_where(dropped == 0, dropped), cmap="autumn", alpha=0.35)
            ax[k].contour(mask[d], levels=[0.5], colors="cyan", linewidths=0.5)
            ax[k].set_title(f"slice {d}/{D}"); ax[k].axis("off")
        tag = "LOW" if r.image_id in set(low.image_id) else "TYPICAL"
        fig.suptitle(f"{tag}  {r.image_id}  kept {s['kept_patches']}/{s['total_patches']} patches  "
                     f"| red = dropped patch, cyan = 10th-percentile mask edge", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"{tag}_{r.image_id}.png", dpi=110); plt.close(fig)

d = pd.DataFrame(rows)
d.to_csv(out / "token_diagnostics.csv", index=False)
pd.set_option("display.width", 200)
print(d[["n_tokens", "kept_patches", "total_patches", "frac_zero_voxels", "p10_over_p99", "series"]].to_string(index=False))
if a.all:
    d["low"] = d.n_tokens < 500
    print("\nshare of low-token scans by series description:")
    print(d.groupby("series").agg(n=("low", "size"), low=("low", "sum")).sort_values("low", ascending=False).head(8))
    print("\ncorrelation n_tokens vs frac_zero_voxels:", round(d.n_tokens.corr(d.frac_zero_voxels), 2))
print(f"\nPNGs and CSV in {out}/")
