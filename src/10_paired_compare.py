"""Paired comparison of two models evaluated on the SAME test subjects. CPU only.

Usage:
    python 10_paired_compare.py preds/abmil2_3class_otsu_ensemble.csv preds/abmil2_3class_allvisits_otsu_ensemble.csv

Resamples subjects with replacement (2,000 times), and for each resample computes
(model B minus model A) on exactly the same subjects. A difference counts as significant
when its 95% interval excludes 0. Much more sensitive than comparing two separate intervals.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

a_path, b_path = sys.argv[1], sys.argv[2]
n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 2000


def load(p):
    d = pd.read_csv(p)
    pc = sorted([c for c in d.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    d["hard"] = d["pred"] if "pred" in d.columns else d[pc].values.argmax(1)
    return d.set_index("subject_id"), pc


A, pcA = load(a_path)
B, pcB = load(b_path)
common = A.index.intersection(B.index)
assert len(common) > 0, "no common subjects"
A, B = A.loc[common], B.loc[common]
assert (A.label == B.label).all(), "labels differ between files"
y = A.label.values
K = len(pcA)
names = ["CN", "MCI", "AD"] if K == 3 else ["CN", "AD"]


def metrics(idx):
    out = {}
    for tag, D, pc in (("A", A, pcA), ("B", B, pcB)):
        yy, hh, P = y[idx], D.hard.values[idx], D[pc].values[idx]
        out[f"bal_{tag}"] = balanced_accuracy_score(yy, hh)
        try:
            out[f"auc_{tag}"] = roc_auc_score(yy, P[:, 1]) if K == 2 else roc_auc_score(yy, P, multi_class="ovr")
        except ValueError:
            out[f"auc_{tag}"] = np.nan
        for k, n in enumerate(names):
            sel = yy == k
            out[f"sens_{n}_{tag}"] = np.mean(hh[sel] == k) if sel.any() else np.nan
    return out


obs = metrics(np.arange(len(y)))
rng = np.random.default_rng(0)
boots = pd.DataFrame([metrics(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])

print(f"A = {a_path}\nB = {b_path}\n{len(common)} paired test subjects, {n_boot} bootstrap resamples\n")
rows = []
for m in ["bal", "auc"] + [f"sens_{n}" for n in names]:
    d = boots[f"{m}_B"] - boots[f"{m}_A"]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    rows.append({"metric": m, "A": obs[f"{m}_A"], "B": obs[f"{m}_B"], "B_minus_A": obs[f"{m}_B"] - obs[f"{m}_A"],
                 "ci_low": lo, "ci_high": hi, "p_boot": min(p, 1.0), "significant": bool(lo > 0 or hi < 0)})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
