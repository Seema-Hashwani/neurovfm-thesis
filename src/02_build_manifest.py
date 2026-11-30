"""Build manifest.csv: one row per subject (one scan each), with label + demographics.

Works with both ADNI download formats:
  * NIfTI:  .../002_S_0295/<description>/<date>/I45108/ADNI_002_S_0295_..._I45108.nii
  * DICOM:  .../002_S_0295/<description>/<date>/I45108/*.dcm   (folder used as the scan)

Labels come from ANY of these sources (use at least one):
  --collection_csv  the CSV LONI gives with the download (columns like
                    'Image Data ID', 'Subject', 'Group', 'Sex', 'Age')  <- easiest
  --adsl            ADSL.csv converted from the ADNIMERGE2 R package (one row per subject:
                    DX, AGE, SEX, EDUC, RACE, ETHNIC, APOE)            <- best for fairness work
  --adnimerge       old-style ADNIMERGE.csv (DX_bl, AGE, PTGENDER)
Priority for the label: ADSL > ADNIMERGE > collection CSV; the others fill gaps.

Usage:
    python 02_build_manifest.py --data_dir /path/to/ADNI --collection_csv ADNI1_Screening_1.5T.csv
    python 02_build_manifest.py --data_dir /path/to/ADNI --collection_csv <csv> --adsl ADSL.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", "--nifti_dir", dest="data_dir", required=True)
ap.add_argument("--collection_csv", default=None)
ap.add_argument("--adnimerge", default=None)
ap.add_argument("--adsl", default=None)
ap.add_argument("--rid_map", nargs="+", default=None,
                help="CSV(s) with PTID and RID columns (e.g. DXSUM.csv PTDEMOG.csv), used to link "
                     "ADSL's numeric SUBJID (= RID) to folder IDs like 002_S_0295")
ap.add_argument("--out", default="manifest.csv")
args = ap.parse_args()
assert args.collection_csv or args.adnimerge or args.adsl, \
    "give at least one of --collection_csv, --adsl, --adnimerge"

SUBJ_RE = re.compile(r"(\d{3}_S_\d{4,5})")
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

if args.adsl:
    ad = pd.read_csv(args.adsl, low_memory=False)
    pat = r"\d{3}_S_\d{4,5}"
    rate = {c: ad[c].astype(str).str.fullmatch(pat).mean() for c in ("USUBJID", "SUBJID", "PTID") if c in ad}
    best = max(rate, key=rate.get) if rate else None
    if best and rate[best] > 0.5:
        ad["subject_id"] = ad[best].astype(str)
        print(f"ADSL: using '{best}' as subject ID")
    else:
        # ADNIMERGE2 ADSL: SUBJID is the numeric RID -> translate with a PTID/RID table
        assert args.rid_map, ("ADSL has no 002_S_0295-style IDs; add --rid_map with DXSUM.csv "
                              "and/or PTDEMOG.csv (tables that have both PTID and RID)")
        maps = []
        for f in args.rid_map:
            t = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("PTID", "RID"))
            maps.append(t.dropna())
        rmap = pd.concat(maps).drop_duplicates("RID")
        rmap["RID"] = pd.to_numeric(rmap.RID, errors="coerce").astype("Int64")
        ad["RID"] = pd.to_numeric(ad.SUBJID, errors="coerce").astype("Int64")
        ad = ad.merge(rmap.rename(columns={"PTID": "subject_id"}), on="RID", how="left")
        print(f"ADSL: linked SUBJID (RID) to PTID for {ad.subject_id.notna().mean():.0%} of ADSL rows")
        ad = ad.dropna(subset=["subject_id"])
    keep = {"DX": "dx_adsl", "AGE": "age_adsl", "SEX": "sex_adsl"}
    extra = [c for c in ("EDUC", "RACE", "ETHNIC", "APOE", "ORIGPROT") if c in ad]
    ad = ad[["subject_id"] + [c for c in keep if c in ad] + extra].rename(columns=keep)
    ad.columns = [c.lower() if c in extra else c for c in ad.columns]
    n_img_subj = df.subject_id.nunique()
    found = df.subject_id.isin(ad.subject_id).groupby(df.subject_id).first().sum()
    print(f"ADSL: {found}/{n_img_subj} image subjects found in ADSL")
    print("ADSL baseline DX values (all ADSL):", ad.dx_adsl.value_counts(dropna=False).to_dict())
    df = df.merge(ad.drop_duplicates("subject_id"), on="subject_id", how="left")

first = lambda *cols: df[[c for c in cols if c in df]].bfill(axis=1).iloc[:, 0] \
    if any(c in df for c in cols) else pd.Series(pd.NA, index=df.index)
df["dx_raw"] = first("dx_adsl", "dx_am", "dx_coll")
df["age"] = pd.to_numeric(first("age_adsl", "age_am", "age_coll"), errors="coerce")
df["sex"] = first("sex_adsl", "sex_am", "sex_coll")
if "dx_adsl" in df and "dx_coll" in df:   # how often do the two sources disagree?
    both = df.dropna(subset=["dx_adsl", "dx_coll"])
    print("ADSL DX vs collection Group (rows = ADSL):")
    print(pd.crosstab(both.dx_adsl, both.dx_coll))
df = df.drop(columns=[c for c in df.columns if c.endswith(("_am", "_coll", "_adsl"))])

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
def to_label(v):
    v = str(v).strip().upper()
    if v in LABEL_MAP:
        return LABEL_MAP[v]
    if v in ("NL", "NORMAL", "COGNITIVELY NORMAL", "CU"):
        return 0
    if "MCI" in v or "MILD COGNITIVE" in v:
        return 1
    if v in ("DEM", "AD DEMENTIA") or "DEMENTIA" in v or "ALZHEIMER" in v:
        return 2
    return None   # SMC, missing, unknown -> dropped
df["label"] = df.dx_raw.map(to_label)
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
