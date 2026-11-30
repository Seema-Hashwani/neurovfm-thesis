"""Subject-level stratified 5-fold split with an inner validation set.

Usage:
    python 03_make_splits.py --manifest manifest.csv --out splits.csv

Output columns: subject_id, fold, role   (role in {train, val, test})
One row per (subject, fold). Commit splits.csv to Git and NEVER regenerate it.
"""
import argparse
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--out", default="splits.csv")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--val_frac", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

df = pd.read_csv(args.manifest)
subj = df.groupby("subject_id").label.first().reset_index()   # one label per subject

# `subj` has exactly one row per subject, so splitting its rows IS a subject-level split
# (no subject can land in two folds). Plain StratifiedKFold balances classes per fold better
# than StratifiedGroupKFold does.
skf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=args.seed)
out = []
for fold, (trval_idx, test_idx) in enumerate(skf.split(subj, subj.label)):
    trval, test = subj.iloc[trval_idx], subj.iloc[test_idx]
    tr, va = train_test_split(trval, test_size=args.val_frac, stratify=trval.label,
                              random_state=args.seed + fold)
    for role, part in (("train", tr), ("val", va), ("test", test)):
        out += [{"subject_id": s, "fold": fold, "role": role} for s in part.subject_id]

splits = pd.DataFrame(out)

# Leakage checks
for f in range(args.k):
    s = splits[splits.fold == f]
    sets = {r: set(s[s.role == r].subject_id) for r in ("train", "val", "test")}
    assert not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"]) \
        and not (sets["train"] & sets["val"]), f"subject overlap in fold {f}"
tests = splits[splits.role == "test"]
assert tests.subject_id.is_unique and len(tests) == len(subj), "each subject must be tested exactly once"

splits.to_csv(args.out, index=False)
lab = subj.set_index("subject_id").label
print(splits.assign(label=splits.subject_id.map(lab))
      .groupby(["fold", "role"]).label.value_counts().unstack(fill_value=0))
print(f"wrote {args.out}")
