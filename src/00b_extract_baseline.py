"""Extract ONLY each subject's baseline scan (sc, else bl, else earliest visit) from a big
LONI zip, instead of unzipping every visit.

Usage:
    python 00b_extract_baseline.py --zip "/mnt/d/ADNI1_Complete 1Yr 1.5T.zip" \
        --collection_csv ~/thesis/data/ADNI1_Complete_1Yr_1.5T_11_22_2026.csv \
        --out ~/thesis/data
    add --list_only first to see what WOULD be extracted (fast, writes nothing)

Files keep their LONI folder layout, so the result is <out>/ADNI/<PTID>/.../I12345/...
Re-running skips files that are already extracted with the right size.
"""
import argparse
import re
import time
import zipfile
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True)
ap.add_argument("--collection_csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--list_only", action="store_true")
ap.add_argument("--all_visits", action="store_true",
                help="extract EVERY scan in the CSV (all visits), not just one baseline scan per subject")
a = ap.parse_args()

# ---- 1. which image IDs do we want? one per subject, earliest visit ----
col = pd.read_csv(Path(a.collection_csv).expanduser())
norm = {c.lower().replace(" ", "").replace("_", ""): c for c in col.columns}
pick = lambda *n: next((norm[x] for x in n if x in norm), None)
c_id, c_sub, c_vis = pick("imagedataid", "imageid"), pick("subject", "subjectid", "ptid"), pick("visit", "viscode")
assert c_id and c_sub, f"need image ID and subject columns, got {list(col.columns)}"


def rank(v):
    v = str(v).strip().lower()
    if v in ("sc", "screening"):
        return 0
    if v in ("bl", "baseline"):
        return 1
    m = re.search(r"(\d+)", v)
    return 2 + int(m.group(1)) if m else 999


col["_r"] = col[c_vis].map(rank) if c_vis else 0
col["_n"] = col[c_id].astype(str).str.lstrip("I").astype(int)
first = col.sort_values(["_r", "_n"]).drop_duplicates(c_sub)
want = set(col._n.astype(str)) if a.all_visits else set(first._n.astype(str))
print(f"CSV: {len(col)} scans, {col[c_sub].nunique()} subjects -> want {len(want)} "
      f"{'scans (all visits)' if a.all_visits else 'baseline scans'}")
if c_vis:
    print("visits chosen:", first[c_vis].value_counts().to_dict())

# ---- 2. scan the zip's file list (fast: reads only the index at the end) ----
t0 = time.time()
try:
    zf = zipfile.ZipFile(Path(a.zip).expanduser())
except zipfile.BadZipFile as e:
    raise SystemExit(f"ZIP IS INCOMPLETE OR DAMAGED ({e}). Re-download it.")
img_re = re.compile(r"(?:^|[/_])I(\d{3,})(?:\.nii|\.dcm|/|$)", re.I)
members, found = [], set()
for info in zf.infolist():
    if info.is_dir():
        continue
    m = img_re.search(info.filename)
    if m and m.group(1) in want:
        members.append(info)
        found.add(m.group(1))
size_gb = sum(i.file_size for i in members) / 1e9
print(f"zip has {len(zf.infolist())} entries (read in {time.time() - t0:.0f}s); "
      f"{len(members)} files for {len(found)}/{len(want)} wanted scans, {size_gb:.1f} GB to extract")
missing = want - found
if missing:
    print(f"WARNING: {len(missing)} wanted scans are not in this zip (other zip parts, or not downloaded)")
if a.list_only:
    for i in members[:5]:
        print("  e.g.", i.filename)
    raise SystemExit("list only - nothing extracted")

# ---- 3. extract just those files ----
out = Path(a.out).expanduser()
done = skipped = 0
t0 = time.time()
for k, info in enumerate(members, 1):
    target = out / info.filename
    if target.exists() and target.stat().st_size == info.file_size:
        skipped += 1
        continue
    zf.extract(info, out)
    done += 1
    if k % 50 == 0 or k == len(members):
        el = time.time() - t0
        print(f"  {k}/{len(members)} files  ({el / 60:.1f} min elapsed)")
print(f"finished: extracted {done}, already present {skipped}, into {out / 'ADNI'}")
