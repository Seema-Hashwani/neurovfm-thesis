"""Compute the proposal's Section 3.3 metrics from saved test-fold predictions.

Usage:
    python 07_evaluate.py preds/majority_3class.csv preds/age_sex_3class.csv \
        preds/linear_probe_3class.csv preds/abmil_3class_seed*.csv

Prints a results table (mean ± std over folds, plus a 95% subject-bootstrap CI for
balanced accuracy) and saves a confusion matrix + ROC figure per input file in figures/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)

NAMES = {3: ["CN", "MCI", "AD"], 2: ["CN", "AD"]}
Path("figures").mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def metrics(y, P, pred=None):
    if pred is None:
        pred = P.argmax(1)
    K = P.shape[1]
    out = {"bal_acc": balanced_accuracy_score(y, pred),
           "macro_f1": f1_score(y, pred, average="macro")}
    try:
        out["macro_auc"] = (roc_auc_score(y, P[:, 1]) if K == 2
                            else roc_auc_score(y, P, multi_class="ovr", average="macro"))
    except ValueError:
        out["macro_auc"] = np.nan
    cm = confusion_matrix(y, pred, labels=range(K))
    for k, n in enumerate(NAMES[K]):
        tp = cm[k, k]; fn = cm[k].sum() - tp; fp = cm[:, k].sum() - tp; tn = cm.sum() - tp - fn - fp
        out[f"sens_{n}"] = tp / max(tp + fn, 1)
        out[f"spec_{n}"] = tn / max(tn + fp, 1)
    return out


table = []
for f in sys.argv[1:]:
    d = pd.read_csv(f)
    pcols = sorted([c for c in d.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    K = len(pcols)
    has_pred = "pred" in d.columns          # v2 / ordinal files carry their own hard predictions
    per_fold = pd.DataFrame([metrics(g.label.values, g[pcols].values, g.pred.values if has_pred else None)
                             for _, g in d.groupby("fold")])
    y, P = d.label.values, d[pcols].values
    hard = d.pred.values if has_pred else P.argmax(1)
    boots = [balanced_accuracy_score(y[i], hard[i])
             for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
    row = {"model": Path(f).stem}
    for c in per_fold.columns:
        row[c] = f"{per_fold[c].mean():.3f} ± {per_fold[c].std():.3f}"
    row["bal_acc_95CI"] = f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"
    table.append(row)

    # Figures: pooled confusion matrix + one-vs-rest ROC
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ConfusionMatrixDisplay(confusion_matrix(y, hard, labels=range(K)),
                           display_labels=NAMES[K]).plot(ax=ax[0], colorbar=False, cmap="Blues")
    ax[0].set_title("Confusion matrix (all test folds)")
    for k in range(K) if K > 2 else [1]:
        fpr, tpr, _ = roc_curve(y == k, P[:, k])
        ax[1].plot(fpr, tpr, label=f"{NAMES[K][k]} vs rest (AUC {roc_auc_score(y == k, P[:, k]):.2f})")
    ax[1].plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    ax[1].legend(loc="lower right", fontsize=8)
    fig.suptitle(Path(f).stem); fig.tight_layout()
    fig.savefig(f"figures/{Path(f).stem}.png", dpi=150); plt.close(fig)

res = pd.DataFrame(table)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(res.to_string(index=False))
res.to_csv("figures/results_table.csv", index=False)
print("saved figures/ and figures/results_table.csv")
