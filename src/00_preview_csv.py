"""Look inside the LONI collection CSV before the images arrive, and (optionally)
write a TEST manifest with fake paths so you can dry-run scripts 03-07 on the GPU.

Usage:
    python 00_preview_csv.py --collection_csv ../../data/ADNI1_Complete_1Yr_1.5T.csv
    python 00_preview_csv.py --collection_csv ... --write_test_manifest test_manifest.csv

The test manifest is ONLY for dry runs with make_fake_tokens.py. The real manifest
comes from 02_build_manifest.py once the images are downloaded.
"""
import argparse
import re
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--collection_csv", required=True)
ap.add_argument("--write_test_manifest", default=None)
a = ap.parse_args()

col = pd.read_csv(a.collection_csv)
print("columns:", list(col.columns))
norm = {c.lower().replace(" ", "").replace("_", ""): c for c in col.columns}
pick = lambda *n: next((norm[x] for x in n if x in norm), None)
c_id, c_sub, c_grp = pick("imagedataid", "imageid"), pick("subject", "subjectid", "ptid"), pick("group", "researchgroup")
c_vis, c_sex, c_age, c_desc = pick("visit", "viscode"), pick("sex"), pick("age"), pick("description")
assert c_id and c_sub and c_grp, "could not find image ID / subject / group columns"

print(f"\nscans: {len(col)}   subjects: {col[c_sub].nunique()}   "
      f"scans per subject: {len(col) / col[c_sub].nunique():.1f}")
if c_vis:
    print("visits:", col[c_vis].value_counts().to_dict())
if c_desc:
    print("scan types:", col[c_desc].value_counts().head(5).to_dict())


def rank(v):
    v = str(v).strip().lower()
    if v in ("sc", "screening"): return 0
    if v in ("bl", "baseline"): return 1
    m = re.search(r"(\d+)", v)
    return 2 + int(m.group(1)) if m else 999


col["_r"] = col[c_vis].map(rank) if c_vis else 0
col["_n"] = col[c_id].astype(str).str.lstrip("I").astype(int)
first = col.sort_values(["_r", "_n"]).drop_duplicates(c_sub)
print("\nbaseline diagnosis, one scan per subject:", first[c_grp].value_counts().to_dict())

if a.write_test_manifest:
    lab = {"CN": 0, "MCI": 1, "EMCI": 1, "LMCI": 1, "AD": 2}
    m = pd.DataFrame({
        "subject_id": first[c_sub].values,
        "image_id": "I" + first[c_id].astype(str).str.lstrip("I").values,
        "scan_path": "FAKE",
        "label": first[c_grp].astype(str).str.upper().map(lab).values,
        "age": pd.to_numeric(first[c_age], errors="coerce").values if c_age else 70.0,
        "sex": first[c_sex].values if c_sex else "M",
    }).dropna(subset=["label"])
    m["label"] = m.label.astype(int)
    m["site"] = m.subject_id.str[:3]
    m.to_csv(a.write_test_manifest, index=False)
    print(f"\nwrote TEST manifest {a.write_test_manifest}: {len(m)} subjects (fake paths, dry runs only)")
