"""Build one vector per scan from cached token embeddings, with different pooling.
The output CSV has the same format as embeddings/pooled.csv, so 05_linear_probe.py reads it.

Usage:
    python make_pooled.py --tokens embeddings/tokens --manifest manifest.csv --pool meanstd \
        --out embeddings/pooled_meanstd.csv
Pooling options:
    mean     average of tokens (same as pooled.csv)                       768 values
    max      per-dimension maximum                                        768 values
    meanstd  average and standard deviation, concatenated                 1536 values
    meanmax  average and maximum, concatenated                            1536 values
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="embeddings/tokens")
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--pool", choices=["mean", "max", "meanstd", "meanmax"], required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = []
for iid in tqdm(pd.read_csv(a.manifest).image_id):
    p = Path(a.tokens) / f"{iid}.pt"
    if not p.exists():
        continue
    t = torch.load(p).float()
    parts = {"mean": [t.mean(0)], "max": [t.max(0).values],
             "meanstd": [t.mean(0), t.std(0)], "meanmax": [t.mean(0), t.max(0).values]}[a.pool]
    rows.append([iid] + torch.cat(parts).tolist())
cols = ["image_id"] + [f"e{i}" for i in range(len(rows[0]) - 1)]
pd.DataFrame(rows, columns=cols).to_csv(a.out, index=False)
print(f"wrote {a.out}: {len(rows)} scans x {len(cols) - 1} features ({a.pool})")
