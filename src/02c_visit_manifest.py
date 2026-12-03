"""Visit-level manifest: every extracted ADNI scan with the diagnosis AT THAT VISIT.
Used only to add follow-up scans of TRAINING subjects (06b --extra_train). Test and validation
stay one baseline scan per subject, from manifest.csv and the frozen splits.

Usage:
    python 02c_visit_manifest.py --data_dir ~/thesis/data/ADNI \
        --collection_csv ~/thesis/data/ADNI1_Complete_1Yr_1.5T_11_22_2026.csv \
        --dxsum ~/thesis/data/DXSUM.csv --base_manifest manifest.csv --out manifest_allvisits.csv

Labels: screening/baseline scans keep the ADSL label from manifest.csv (same as the main
experiment). Follow-up scans (m06, m12, ...) take DXSUM's diagnosis for that visit
(1/CN -> 0, 2/MCI -> 1, 3/Dementia -> 2). Scans without a visit diagnosis are dropped.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--collection_csv", required=True)
ap.add_argument("--dxsum", required=True)
ap.add_argument("--base_manifest", default="manifest.csv")
ap.add_argument("--out", default="manifest_allvisits.csv")
a = ap.parse_args()

# ---- 1. scans on disk
img_re = re.compile(r"_I(\d+)\.nii")
scans = {}
for p in Path(a.data_dir).expanduser().rglob("*.nii*"):
    m = img_re.search(p.name)
    if m:
        scans["I" + m.group(1)] = str(p.resolve())
print(f"scans on disk: {len(scans)}")

# ---- 2. image -> subject, visit (collection CSV)
col = pd.read_csv(Path(a.collection_csv).expanduser())
norm = {c.lower().replace(" ", "").replace("_", ""): c for c in col.columns}
pick = lambda *n: next((norm[x] for x in n if x in norm), None)
c_id, c_sub, c_vis = pick("imagedataid", "imageid"), pick("subject", "subjectid", "ptid"), pick("visit", "viscode")
col = col.rename(columns={c_id: "image_id", c_sub: "subject_id", c_vis: "visit"})
col["image_id"] = "I" + col.image_id.astype(str).str.lstrip("I")
col["visit"] = col.visit.astype(str).str.strip().str.lower()
col = col[col.image_id.isin(scans)][["image_id", "subject_id", "visit"]].drop_duplicates("image_id")
col["scan_path"] = col.image_id.map(scans)

# ---- 3. visit diagnosis from DXSUM
dx = pd.read_csv(Path(a.dxsum).expanduser(), low_memory=False)
print("DXSUM DIAGNOSIS values:", dx["DIAGNOSIS"].value_counts(dropna=False).head(8).to_dict())


def to_label(v):
    s = str(v).strip().upper()
    if s in ("1", "1.0", "CN", "NL", "NORMAL"):
        return 0
    if s in ("2", "2.0", "MCI") or "MCI" in s:
        return 1
    if s in ("3", "3.0", "AD", "DEMENTIA", "DEM") or "DEMENTIA" in s:
        return 2
    return None


dx["vlabel"] = dx["DIAGNOSIS"].map(to_label)
dx = dx.dropna(subset=["vlabel"])
lab = {}
for vc in ("VISCODE2", "VISCODE"):
    if vc in dx:
        for r in dx[["PTID", vc, "vlabel"]].itertuples(index=False):
            lab.setdefault((r[0], str(r[1]).strip().lower()), int(r[2]))

# ---- 4. assemble
base = pd.read_csv(a.base_manifest)[["subject_id", "image_id", "label"]]
base_label = dict(zip(base.subject_id, base.label))
base_imgs = set(base.image_id)
col = col[col.subject_id.isin(base_label)]          # only subjects in the main cohort


def visit_label(r):
    if r.image_id in base_imgs:
        return base_label[r.subject_id]              # the baseline scan: same label as main experiment
    v = r.visit
    for key in (v, "bl" if v in ("sc", "scmri") else v):
        if (r.subject_id, key) in lab:
            return lab[(r.subject_id, key)]
    return None


col["label"] = col.apply(visit_label, axis=1)
col["is_baseline"] = col.image_id.isin(base_imgs)
n0 = len(col)
col = col.dropna(subset=["label"]).copy()
col["label"] = col.label.astype(int)
col.to_csv(a.out, index=False)

fu = col[~col.is_baseline]
changed = (fu.label != fu.subject_id.map(base_label)).sum()
print(f"wrote {a.out}: {len(col)} scans ({col.is_baseline.sum()} baseline + {len(fu)} follow-up) "
      f"from {col.subject_id.nunique()} subjects; dropped {n0 - len(col)} without a visit diagnosis")
print("follow-up visits:", fu.visit.value_counts().to_dict())
print("follow-up labels (0=CN, 1=MCI, 2=AD):", fu.label.value_counts().sort_index().to_dict())
print(f"follow-up scans whose diagnosis differs from baseline (e.g. MCI -> AD): {changed}")
