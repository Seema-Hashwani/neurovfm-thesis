"""Baselines + linear probe on mean-pooled NeuroVFM embeddings. CPU only, seconds to run.

Usage:
    python 05_linear_probe.py --manifest manifest.csv --splits splits.csv \
        --pooled embeddings/pooled.csv --task 3class      # or --task cn_ad

Writes preds/<model>_<task>.csv with columns: subject_id, fold, label, p0..pK
(the format 07_evaluate.py reads) and prints balanced accuracy per fold.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--splits", default="splits.csv")
ap.add_argument("--pooled", default="embeddings/pooled.csv")
ap.add_argument("--task", choices=["3class", "cn_ad"], default="3class")
ap.add_argument("--out_dir", default="preds")
args = ap.parse_args()

df = pd.read_csv(args.manifest).merge(pd.read_csv(args.pooled), on="image_id").copy()
if args.task == "cn_ad":
    df = df[df.label.isin([0, 2])].copy()
    df["label"] = (df.label == 2).astype(int)
emb_cols = [c for c in df.columns if c.startswith("e") and c[1:].isdigit()]
df["sex_m"] = (df.sex.astype(str).str.lower().str.startswith("m")).astype(float)
splits = pd.read_csv(args.splits)
classes = sorted(df.label.unique())

FEATURES = {
    "majority": ["age"],                 # features ignored by DummyClassifier
    "age_sex": ["age", "sex_m"],
    "linear_probe": emb_cols,
}
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def make_model(name, C=1.0):
    if name == "majority":
        return DummyClassifier(strategy="prior")
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


Path(args.out_dir).mkdir(exist_ok=True)
for name, feats in FEATURES.items():
    rows, scores = [], []
    for fold in sorted(splits.fold.unique()):
        s = splits[splits.fold == fold]
        part = {r: df[df.subject_id.isin(s[s.role == r].subject_id)] for r in ("train", "val", "test")}
        Xtr, ytr = part["train"][feats].values, part["train"].label.values
        Xva, yva = part["val"][feats].values, part["val"].label.values

        # choose C on validation subjects only
        best_C = 1.0
        if name != "majority":
            val_scores = {C: balanced_accuracy_score(yva, make_model(name, C).fit(Xtr, ytr).predict(Xva))
                          for C in C_GRID}
            best_C = max(val_scores, key=val_scores.get)

        # refit on train+val with chosen C, predict test
        trva = pd.concat([part["train"], part["val"]])
        model = make_model(name, best_C).fit(trva[feats].values, trva.label.values)
        te = part["test"]
        proba = model.predict_proba(te[feats].values)
        scores.append(balanced_accuracy_score(te.label, proba.argmax(1)))
        for sid, y, p in zip(te.subject_id, te.label, proba):
            rows.append({"subject_id": sid, "fold": fold, "label": y,
                         **{f"p{k}": p[k] for k in range(len(classes))}})
    pd.DataFrame(rows).to_csv(f"{args.out_dir}/{name}_{args.task}.csv", index=False)
    print(f"{name:13s} {args.task}: balanced acc = {np.mean(scores):.3f} ± {np.std(scores):.3f}"
          f"   per fold {np.round(scores, 3).tolist()}")
