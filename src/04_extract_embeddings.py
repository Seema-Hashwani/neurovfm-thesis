"""Run frozen NeuroVFM once over every scan and cache the outputs.

Usage:
    python 04_extract_embeddings.py --manifest manifest.csv --out embeddings/

Saves:
    embeddings/tokens/<image_id>.pt   float16 [N_tokens, 768]   (attention head, occlusion later)
    embeddings/pooled.csv             image_id + 768 mean-pooled values (linear probe)
    embeddings/log.csv                image_id, n_tokens, seconds, error
Re-running skips scans that are already done.
"""
import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from neurovfm.pipelines import load_encoder

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--out", default="embeddings")
ap.add_argument("--keep_background", action="store_true",
                help="feed ALL patches to NeuroVFM (no background filter); same as --mask none")
ap.add_argument("--mask", choices=["p10", "otsu", "none"], default="p10",
                help="background mask: p10 = released NeuroVFM code (10th percentile); "
                     "otsu = Otsu threshold + hole filling (scanner-independent head mask, as the "
                     "paper describes for its institutional data); none = keep every patch")
args = ap.parse_args()

out = Path(args.out)
(out / "tokens").mkdir(parents=True, exist_ok=True)
df = pd.read_csv(args.manifest)

encoder, preproc = load_encoder("mlinslab/neurovfm-encoder", device="cuda")
encoder.model.eval()
if args.keep_background:
    args.mask = "none"
preproc.remove_background = args.mask != "none"
if args.mask == "otsu":
    import numpy as np
    from scipy import ndimage
    import neurovfm.data.preprocess as nvp

    def otsu_head_mask(img_arr):
        """Otsu threshold on intensities, then fill holes so dark CSF inside the head stays."""
        v = img_arr[np.isfinite(img_arr)].ravel()
        hist, edges = np.histogram(v, bins=256)
        p = hist / hist.sum()
        centers = (edges[:-1] + edges[1:]) / 2
        w0 = np.cumsum(p); w1 = 1 - w0
        mu0 = np.cumsum(p * centers) / np.maximum(w0, 1e-12)
        mu_t = (p * centers).sum()
        mu1 = (mu_t - np.cumsum(p * centers)) / np.maximum(w1, 1e-12)
        t = centers[np.argmax(w0 * w1 * (mu0 - mu1) ** 2)]
        mask = img_arr > t
        mask = ndimage.binary_closing(mask, iterations=2)
        mask = ndimage.binary_fill_holes(mask)
        for d in range(mask.shape[0]):          # also fill per slice (open ventricles)
            mask[d] = ndimage.binary_fill_holes(mask[d])
        return mask

    nvp.get_background_mask_mri = otsu_head_mask   # used inside prepare_for_inference
print("background mask:", {"p10": "10th percentile (released NeuroVFM code)",
                           "otsu": "Otsu + hole filling", "none": "OFF (all patches kept)"}[args.mask])

log_path = out / "log.csv"
log = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []

# A scan that kills the whole process (e.g. "Floating point exception", a C-level crash that
# try/except cannot catch) would crash every re-run. We note each scan before starting it;
# if a previous run died on it (noted, but no token file), it is skipped and logged.
started_path = out / "started.txt"
started = set(started_path.read_text().split()) if started_path.exists() else set()
crashed = {i for i in started if not (out / "tokens" / f"{i}.pt").exists()}
logged = {r["image_id"] for r in log}
for i in sorted(crashed - logged):
    print(f"skipping {i}: it crashed a previous run")
    log.append({"image_id": i, "n_tokens": 0, "seconds": 0, "error": "hard crash in previous run (skipped)"})
pd.DataFrame(log).to_csv(log_path, index=False)

for row in tqdm(df.itertuples(), total=len(df)):
    tok_path = out / "tokens" / f"{row.image_id}.pt"
    if tok_path.exists() or row.image_id in crashed:
        continue
    with open(started_path, "a") as f:
        f.write(f"{row.image_id}\n")
    t0 = time.time()
    try:
        batch = preproc.load_study([row.scan_path], modality="mri")  # list = one volume, even for a DICOM folder
        with torch.no_grad():
            embs = encoder.embed(batch).float()
        if not torch.isfinite(embs).all():
            raise ValueError("non-finite values in embedding")
        torch.save(embs.half().cpu(), tok_path)
        log.append({"image_id": row.image_id, "n_tokens": embs.shape[0],
                    "seconds": round(time.time() - t0, 2), "error": ""})
    except Exception as e:  # keep going; inspect failures afterwards
        traceback.print_exc()
        log.append({"image_id": row.image_id, "n_tokens": 0,
                    "seconds": round(time.time() - t0, 2), "error": repr(e)[:300]})
        torch.cuda.empty_cache()
    pd.DataFrame(log).to_csv(log_path, index=False)

# Mean-pooled vectors for every successfully embedded scan
pooled = []
for row in df.itertuples():
    p = out / "tokens" / f"{row.image_id}.pt"
    if p.exists():
        pooled.append([row.image_id] + torch.load(p).float().mean(0).tolist())
cols = ["image_id"] + [f"e{i}" for i in range(len(pooled[0]) - 1)]
pd.DataFrame(pooled, columns=cols).to_csv(out / "pooled.csv", index=False)

lg = pd.DataFrame(log)
print(f"done: {len(pooled)}/{len(df)} embedded, {(lg.error.fillna('') != '').sum()} errors")
print("tokens per scan:", lg[lg.n_tokens > 0].n_tokens.describe().round(0).to_dict())
