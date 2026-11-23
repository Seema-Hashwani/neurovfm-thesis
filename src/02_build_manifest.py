"""Build manifest.csv: one row per subject (one scan each), with label + demographics.

Works with both ADNI download formats:
  * NIfTI:  .../002_S_0295/<description>/<date>/I45108/ADNI_002_S_0295_..._I45108.nii
  * DICOM:  .../002_S_0295/<description>/<date>/I45108/*.dcm   (folder used as the scan)

Labels come from EITHER source (use at least one):
  --collection_csv  the CSV LONI gives with the download (columns like
                    'Image Data ID', 'Subject', 'Group', 'Sex', 'Age')  <- easiest
  --adnimerge       ADNIMERGE.csv (baseline diagnosis DX_bl, AGE, PTGENDER)
If both are given, ADNIMERGE's DX_bl is used for the label and the collection CSV fills gaps.

Usage:
    python 02_build_manifest.py --data_dir /path/to/ADNI --collection_csv ADNI1_Screening_1.5T.csv
    python 02_build_manifest.py --data_dir /path/to/ADNI --adnimerge ADNIMERGE.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", "--nifti_dir", dest="data_dir", required=True)
ap.add_argument("--collection_csv", default=None)
ap.add_argument("--adnimerge", default=None)
ap.add_argument("--out", default="manifest.csv")
args = ap.parse_args()
assert args.collection_csv or args.adnimerge, "give --collection_csv and/or --adnimerge"

SUBJ_RE = re.compile(r"(\d{3}_S_\d{4})")
IMG_RE = re.compile(r"(?:^|[_/\\])I(\d{3,})(?:\.nii|$|[_/\\])")
LABEL_MAP = {"CN": 0, "EMCI": 1, "LMCI": 1, "MCI": 1, "AD": 2, "DEMENTIA": 2}  # SMC dropped

# ---------- 1. find scans (NIfTI files, or DICOM folders) ----------
root = Path(args.data_dir)
rows, seen = [], set()
for p in sorted(root.rglob("*")):
    if p.is_file() and p.name.endswith((".nii", ".nii.gz")):
        scan_path = p
    elif p.is_file() and p.suffix.lower() == ".dcm":
        scan_path = p.parent                       # one DICOM series = its folder
    else:
        continue
    if scan_path in seen:
        continue
    seen.add(scan_path)
    s = SUBJ_RE.search(str(scan_path))
    i = IMG_RE.search(scan_path.name) or IMG_RE.search(str(scan_path))
    if s is None or i is None:
        print("SKIP (cannot find subject or image ID in path):", scan_path)
        continue
    rows.append({"subject_id": s.group(1), "image_id": "I" + i.group(1),
                 "scan_path": str(scan_path.resolve()),
                 "format": "dicom" if scan_path.is_dir() else "nifti"})
assert rows, f"no .nii/.nii.gz/.dcm found under {root}"
scans = pd.DataFrame(rows).drop_duplicates("image_id")
print(f"found {len(scans)} scans from {scans.subject_id.nunique()} subjects "
      f"({scans.format.value_counts().to_dict()})")

# ---------- 2. labels + demographics ----------
df = scans.copy()
if args.collection_csv:
    col = pd.read_csv(args.collection_csv)
    norm = {c.lower().replace(" ", "").replace("_", ""): c for c in col.columns}
    pick = lambda *names: next((norm[n] for n in names if n in norm), None)
    cid, cgrp = pick("imagedataid", "imageid", "imageuid"), pick("group", "researchgroup", "dx")
    csex, cage, cvis = pick("sex", "gender"), pick("age"), pick("visit", "viscode")
    assert cid and cgrp, f"collection CSV needs image-ID and group columns; has {list(col.columns)}"
    col = col.rename(columns={cid: "image_id", cgrp: "dx_coll", csex: "sex_coll",
                              cage: "age_coll", cvis: "visit"})
    col["image_id"] = "I" + col.image_id.astype(str).str.lstrip("I")
    keep = ["image_id", "dx_coll"] + [c for c in ("sex_coll", "age_coll", "visit") if c in col]
    df = df.merge(col[keep].drop_duplicates("image_id"), on="image_id", how="left")

if args.adnimerge:
    am = pd.read_csv(args.adnimerge, low_memory=False)
    bl = (am.sort_values("VISCODE").groupby("PTID").first().reset_index()
          if "bl" not in set(am.VISCODE) else am[am.VISCODE == "bl"].drop_duplicates("PTID"))
    bl = bl[["PTID", "DX_bl", "AGE", "PTGENDER"]].rename(
        columns={"PTID": "subject_id", "DX_bl": "dx_am", "AGE": "age_am", "PTGENDER": "sex_am"})
    df = df.merge(bl, on="subject_id", how="left")

first = lambda *cols: df[[c for c in cols if c in df]].bfill(axis=1).iloc[:, 0] \
    if any(c in df for c in cols) else pd.Series(pd.NA, index=df.index)
df["dx_raw"] = first("dx_am", "dx_coll")
df["age"] = pd.to_numeric(first("age_am", "age_coll"), errors="coerce")
df["sex"] = first("sex_am", "sex_coll")
df = df.drop(columns=[c for c in df.columns if c.endswith(("_am", "_coll"))])

# ---------- 3. one scan per subject: earliest visit (sc/bl first), then lowest image ID ----------
def visit_rank(v):
    v = str(v).strip().lower()
    if v in ("sc", "scmri", "screening"):
        return 0
    if v in ("bl", "baseline"):
        return 1
    m = re.search(r"m(\d+)", v) or re.search(r"(\d+)", v)
    return 2 + int(m.group(1)) if m else 999
df["visit_rank"] = df["visit"].map(visit_rank) if "visit" in df else 0
df["img_num"] = df.image_id.str[1:].astype(int)
n_scans = len(df)
df = (df.sort_values(["visit_rank", "img_num"]).drop_duplicates("subject_id")
        .drop(columns=["img_num", "visit_rank"]))
print(f"kept one scan per subject: {n_scans} -> {len(df)}")

# ---------- 4. labels ----------
df["label"] = df.dx_raw.astype(str).str.strip().str.upper().map(LABEL_MAP)
bad = df[df.label.isna()]
if len(bad):
    print(f"dropping {len(bad)} subjects with missing/excluded diagnosis:",
          bad.dx_raw.fillna("missing").value_counts().to_dict())
df = df.dropna(subset=["label"]).copy()
df["label"] = df.label.astype(int)
df["site"] = df.subject_id.str[:3]

df.to_csv(args.out, index=False)
print(f"\nwrote {args.out}: {len(df)} subjects")
print("class counts (0=CN, 1=MCI, 2=AD):", df.label.value_counts().sort_index().to_dict())
print("missing age:", int(df.age.isna().sum()), " missing sex:", int(df.sex.isna().sum()))
print(df.head(3).to_string())
