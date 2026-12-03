"""Contribution 2 (part 1): subgroup performance (fairness) and calibration on ADNI
cross-validated test predictions. CPU only.

Usage:
    python 08_fairness_calibration.py --preds preds/abmil_3class_otsu_seed2.csv --manifest manifest.csv
    (works with any 3-class or CN-vs-AD prediction file from 05, 06 or 06b, incl. *_ensemble.csv)
Writes fairness/<model>_subgroups.csv, fairness/<model>_gaps.csv, fairness/<model>_reliability.png

Subgroups: sex, age band (<70, 70-79, >=80), APOE4 carrier, education (<=12, 13-16, >16 y),
and scanner group from the ADNI processing name (B1-corrected / GradWarp without B1 / no GradWarp).
Each subgroup: n, balanced accuracy with a 95% bootstrap CI, macro AUC, per-class sensitivity.
Binary attributes also get the gap (A minus B) with a 95% bootstrap CI.
Calibration: expected calibration error (ECE, 10 bins, top-label), Brier score, reliability diagram.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--preds", required=True)
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--min_n", type=int, default=20, help="skip subgroups smaller than this")
a = ap.parse_args()
rng = np.random.default_rng(0)
out = Path("fairness"); out.mkdir(exist_ok=True)
model = Path(a.preds).stem

d = pd.read_csv(a.preds)
pcols = sorted([c for c in d.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))
K = len(pcols)
names = ["CN", "MCI", "AD"] if K == 3 else ["CN", "AD"]
d["hard"] = d["pred"] if "pred" in d.columns else d[pcols].values.argmax(1)

m = pd.read_csv(a.manifest)
d = d.merge(m.drop(columns=["label"]), on="subject_id", how="left")
assert d.scan_path.notna().all(), "some prediction subjects are missing from the manifest"

# ---------- subgroup definitions ----------
d["sex_group"] = d.sex.astype(str).str.strip().str.capitalize()
d["age_group"] = pd.cut(d.age, [0, 70, 80, 200], right=False, labels=["<70", "70-79", ">=80"]).astype(str)
d["apoe4"] = np.where(d.apoe.isna(), "unknown",
                      np.where(d.apoe.astype(str).str.contains("4"), "APOE4 carrier", "non-carrier"))
d["educ_group"] = pd.cut(d.educ, [0, 12.5, 16.5, 40], labels=["<=12 y", "13-16 y", ">16 y"]).astype(str)
if "manufacturer" in d.columns and d.manufacturer.notna().any():
    fs = pd.to_numeric(d.get("field_strength"), errors="coerce").round(1) if "field_strength" in d else np.nan
    d["scanner_group"] = d.manufacturer.astype(str).str.split().str[0].str.upper() + " " + pd.Series(fs, index=d.index).astype(str) + "T"
else:
    series = d.scan_path.map(lambda p: Path(p).parts[-4])
    d["scanner_group"] = np.select(
        [series.str.contains("B1_Correction"), series.str.contains("GradWarp")],
        ["GradWarp+B1", "GradWarp, no B1"], default="no GradWarp")
attrs = ["sex_group", "age_group", "apoe4", "educ_group", "scanner_group"]


def bal(y, h):
    return balanced_accuracy_score(y, h) if len(np.unique(y)) > 1 else np.nan


def macro_auc(y, P):
    try:
        return roc_auc_score(y, P[:, 1]) if K == 2 else roc_auc_score(y, P, multi_class="ovr", average="macro")
    except ValueError:
        return np.nan


def boot_ci(y, h):
    vals = []
    for _ in range(a.n_boot):
        i = rng.integers(0, len(y), len(y))
        vals.append(bal(y[i], h[i]))
    return np.nanpercentile(vals, [2.5, 97.5])


rows, gaps = [], []
y_all, h_all, P_all = d.label.values, d.hard.values, d[pcols].values
lo, hi = boot_ci(y_all, h_all)
rows.append({"attribute": "ALL", "group": "all", "n": len(d), "bal_acc": bal(y_all, h_all),
             "ci_low": lo, "ci_high": hi, "macro_auc": macro_auc(y_all, P_all),
             **{f"sens_{n}": np.mean(h_all[y_all == k] == k) for k, n in enumerate(names)}})
for att in attrs:
    groups = [g for g, s in d.groupby(att) if len(s) >= a.min_n and g not in ("nan", "unknown")]
    for g in groups:
        s = d[d[att] == g]
        y, h, P = s.label.values, s.hard.values, s[pcols].values
        lo, hi = boot_ci(y, h)
        rows.append({"attribute": att, "group": g, "n": len(s), "bal_acc": bal(y, h), "ci_low": lo, "ci_high": hi,
                     "macro_auc": macro_auc(y, P),
                     **{f"sens_{n}": (np.mean(h[y == k] == k) if (y == k).any() else np.nan)
                        for k, n in enumerate(names)},
                     **{f"n_{n}": int((y == k).sum()) for k, n in enumerate(names)}})
    if len(groups) == 2:   # gap with bootstrap CI, resampling within each group
        A, B = (d[d[att] == g] for g in groups)
        diffs = []
        for _ in range(a.n_boot):
            ia, ib = rng.integers(0, len(A), len(A)), rng.integers(0, len(B), len(B))
            diffs.append(bal(A.label.values[ia], A.hard.values[ia]) - bal(B.label.values[ib], B.hard.values[ib]))
        g_obs = bal(A.label.values, A.hard.values) - bal(B.label.values, B.hard.values)
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        gaps.append({"attribute": att, "comparison": f"{groups[0]} minus {groups[1]}", "gap": g_obs,
                     "ci_low": lo, "ci_high": hi, "ci_excludes_0": bool(lo > 0 or hi < 0)})

res = pd.DataFrame(rows)
res.to_csv(out / f"{model}_subgroups.csv", index=False)
pd.DataFrame(gaps).to_csv(out / f"{model}_gaps.csv", index=False)

# ---------- calibration ----------
conf = P_all.max(1)
correct = (P_all.argmax(1) == y_all).astype(float)
bins = np.linspace(0, 1, 11)
idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
ece, xs, ys, ns = 0.0, [], [], []
for b in range(10):
    sel = idx == b
    if sel.any():
        ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
        xs.append(conf[sel].mean()); ys.append(correct[sel].mean()); ns.append(sel.sum())
onehot = np.eye(K)[y_all]
brier = np.mean(((P_all - onehot) ** 2).sum(1))

fig, ax = plt.subplots(figsize=(4.8, 4.6))
ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8, label="perfect calibration")
ax.plot(xs, ys, "o-", label=f"model (ECE {ece:.3f})")
for x, yv, n in zip(xs, ys, ns):
    ax.annotate(str(n), (x, yv), textcoords="offset points", xytext=(4, -10), fontsize=7, color="grey")
ax.set(xlabel="Mean predicted confidence", ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1),
       title=f"Reliability: {model}")
ax.legend(loc="upper left", fontsize=8); fig.tight_layout()
fig.savefig(out / f"{model}_reliability.png", dpi=150); plt.close(fig)

# ---------- print ----------
pd.set_option("display.width", 220, "display.max_columns", 20)
show = ["attribute", "group", "n", "bal_acc", "ci_low", "ci_high", "macro_auc"] + [f"sens_{n}" for n in names]
print(res[show].round(3).to_string(index=False))
if gaps:
    print("\nGaps between two groups (balanced accuracy):")
    print(pd.DataFrame(gaps).round(3).to_string(index=False))
print(f"\nCalibration: ECE {ece:.3f}, Brier {brier:.3f}  (top-label confidence, 10 bins)")
print(f"saved {out}/{model}_subgroups.csv, _gaps.csv, _reliability.png")
