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
args = ap.parse_args()

out = Path(args.out)
(out / "tokens").mkdir(parents=True, exist_ok=True)
df = pd.read_csv(args.manifest)

encoder, preproc = load_encoder("mlinslab/neurovfm-encoder", device="cuda")
encoder.model.eval()

log_path = out / "log.csv"
log = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []

for row in tqdm(df.itertuples(), total=len(df)):
    tok_path = out / "tokens" / f"{row.image_id}.pt"
    if tok_path.exists():
        continue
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
