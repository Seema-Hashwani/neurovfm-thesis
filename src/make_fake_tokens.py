"""OPTIONAL: test scripts 05-07 before the GPU arrives, using random 'embeddings'.

Usage:  python make_fake_tokens.py --manifest manifest.csv --out fake_embeddings
Then:   python 05_linear_probe.py --pooled fake_embeddings/pooled.csv
        python 06_train_abmil.py --tokens fake_embeddings/tokens --seeds 0
Results will be near chance (~0.33) because the data are random. Delete the folder afterwards.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--out", default="fake_embeddings")
a = ap.parse_args()
out = Path(a.out); (out / "tokens").mkdir(parents=True, exist_ok=True)
df = pd.read_csv(a.manifest)
pooled = []
for r in df.itertuples():
    t = torch.randn(int(np.random.randint(1200, 1800)), 768)
    torch.save(t.half(), out / "tokens" / f"{r.image_id}.pt")
    pooled.append([r.image_id] + t.mean(0).tolist())
pd.DataFrame(pooled, columns=["image_id"] + [f"e{i}" for i in range(768)]).to_csv(out / "pooled.csv", index=False)
print(f"wrote fake tokens for {len(df)} scans to {out}/")
