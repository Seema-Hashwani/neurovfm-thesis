"""Pick ONE MR session per OASIS-3 participant and write the ID list for OASIS's download script.

For each MR session, find the closest clinical assessment (with a CDR rating) of the same
participant within +/- --window days (OASIS's own recommendation: 365). Then keep, per
participant, the EARLIEST MR session that has such a match (their baseline scan).

Usage:
    python 00c_oasis3_select_sessions.py --mr_sessions oasis3_mr_sessions.csv \
        --clinical oasis3_clinical.csv [--demographics oasis3_demographics.csv] \
        --out_ids oasis3_t1_sessions.csv --out_table oasis3_selected_sessions.csv
Then download only T1w scans (from the oasis-scripts download_scans folder):
    ./download_oasis_scans_wget.sh oasis3_t1_sessions.csv ~/thesis/data/oasis3 <nitrc_user> T1w
If some sessions turn out to have no T1w scan, re-run this script with
    --downloaded_dir ~/thesis/data/oasis3
and it will choose the next-earliest matched session for those participants only.

Labels: CDR 0 -> 0 (CN), 0.5 -> 1 (MCI-like / very mild dementia), >= 1 -> 2 (AD-like).
Column names are detected automatically; the script prints which columns it used.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--mr_sessions", required=True, help="spreadsheet with an MR session ID column (OAS3xxxx_MR_dxxxx)")
ap.add_argument("--clinical", required=True, help="clinical spreadsheet with IDs ending in _dxxxx and a CDR column")
ap.add_argument("--demographics", default=None, help="optional: sex, education, APOE per participant")
ap.add_argument("--window", type=int, default=365)
ap.add_argument("--downloaded_dir", default=None, help="skip sessions already tried that have no T1w")
ap.add_argument("--out_ids", default="oasis3_t1_sessions.csv")
ap.add_argument("--out_table", default="oasis3_selected_sessions.csv")
a = ap.parse_args()

ID_RE = re.compile(r"(OAS3\d{4})_\w+?_d(\d{3,5})$")


def id_column(df, kind):
    """The column whose values look like OAS30001_<kind>_d0123."""
    best, score = None, 0
    for c in df.columns:
        v = df[c].astype(str).str.strip()
        s = v.str.match(rf"OAS3\d{{4}}_{kind}\w*_d\d+$").mean()
        if s > score:
            best, score = c, s
    assert best is not None and score > 0.5, f"no {kind} ID column found in {list(df.columns)[:15]}"
    return best


def parse_ids(df, col):
    m = df[col].astype(str).str.strip().str.extract(ID_RE)
    df["subject"], df["days"] = m[0], pd.to_numeric(m[1])
    return df.dropna(subset=["subject", "days"])


def find_col(df, exact, contains=()):
    low = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    for e in exact:
        if e in low:
            return low[e]
    for c in df.columns:
        if any(k in c.lower() for k in contains):
            return c
    return None


# ---------- MR sessions
mr = pd.read_csv(a.mr_sessions)
mr_id = id_column(mr, "MR")
mr = parse_ids(mr, mr_id).rename(columns={mr_id: "session"})
scans_col = find_col(mr, ["scans", "scantypes"], ("scan",))
if scans_col is not None and mr[scans_col].astype(str).str.contains("T1w").any():
    before = len(mr)
    mr = mr[mr[scans_col].astype(str).str.contains("T1w")]
    print(f"MR sessions: kept {len(mr)}/{before} that list a T1w scan (column '{scans_col}')")
else:
    print(f"MR sessions: {len(mr)} (no scan-type column found; T1w availability checked at download)")

# scanner info per session (from the T1w rows), if the MR file has it (e.g. OASIS3_MR_json.csv)
scanner = {}
fs_col = find_col(mr, ["magneticfieldstrength", "fieldstrength"], ())
man_col = find_col(mr, ["manufacturer"], ())
if fs_col or man_col:
    for sess, g in mr.groupby("session"):
        r0 = g.iloc[0]
        scanner[sess] = {"field_strength": r0[fs_col] if fs_col else np.nan,
                         "manufacturer": r0[man_col] if man_col else np.nan}
    print(f"scanner info from columns '{man_col}' and '{fs_col}'")
mr = mr.drop_duplicates("session")
print(f"unique MR sessions after filtering: {len(mr)} from {mr.subject.nunique()} participants")

# ---------- clinical (CDR)
cl = pd.read_csv(a.clinical, low_memory=False)
cl_id = id_column(cl, "")
cl = parse_ids(cl, cl_id).rename(columns={cl_id: "clinical_id"})
cdr_col = find_col(cl, ["cdr", "cdrtot", "cdrglob", "cdrglobal", "globalcdr"], ())
assert cdr_col, f"no CDR column found; columns: {list(cl.columns)}"
dx_col = find_col(cl, ["dx1", "dx", "diagnosis"], ())
age_col = find_col(cl, ["age", "ageatvisit"], ())
entry_age_col = find_col(cl, ["ageatentry"], ())
print(f"clinical: ID '{cl_id}', CDR '{cdr_col}', dx '{dx_col}', age '{age_col or entry_age_col}'")
cl["cdr"] = pd.to_numeric(cl[cdr_col], errors="coerce")
cl = cl.dropna(subset=["cdr"])

# ---------- match each MR session to the closest clinical visit within the window
rows = []
by_subj = {s: g for s, g in cl.groupby("subject")}
for r in mr.itertuples(index=False):
    g = by_subj.get(r.subject)
    if g is None:
        continue
    gap = (g["days"] - r.days).abs()
    j = gap.idxmin()
    if gap[j] <= a.window:
        c = g.loc[j]
        age = np.nan
        if age_col and pd.notna(c.get(age_col)):
            age = float(c[age_col]) + (r.days - c["days"]) / 365.25
        elif entry_age_col and pd.notna(c.get(entry_age_col)):
            age = float(c[entry_age_col]) + r.days / 365.25
        rows.append({"subject_id": r.subject, "session": r.session, "mr_days": int(r.days),
                     "clinical_id": c["clinical_id"], "clinical_days": int(c["days"]),
                     "gap_days": int(c["days"] - r.days), "cdr": float(c["cdr"]),
                     "dx": c[dx_col] if dx_col else np.nan, "age": round(age, 1) if pd.notna(age) else np.nan,
                     **scanner.get(r.session, {})})
m = pd.DataFrame(rows)
assert len(m), "no MR session matched a clinical visit within the window"

# ---------- skip sessions that were tried but had no T1w
if a.downloaded_dir:
    d = Path(a.downloaded_dir).expanduser()
    have = {p.parent.parent.name for p in d.glob("OAS3*_MR_d*/*/*T1w*.nii*")}
    got_subj = {s.split("_")[0] for s in have}
    tried = {p.name for p in d.glob("OAS3*_MR_d*") if p.is_dir()}
    no_t1 = tried - have
    m = m[~m.session.isin(no_t1)]
    print(f"already downloaded with T1w: {len(have)} sessions; excluded {len(no_t1)} tried without T1w")

# ---------- one session per participant: the earliest matched one
sel = m.sort_values(["subject_id", "mr_days"]).drop_duplicates("subject_id").copy()
if a.downloaded_dir:
    todo = sel[~sel.subject_id.isin(got_subj)]
else:
    todo = sel
sel["label"] = np.select([sel.cdr == 0, sel.cdr == 0.5, sel.cdr >= 1], [0, 1, 2], default=-1)

# ---------- optional demographics
if a.demographics:
    dm = pd.read_csv(a.demographics, low_memory=False)
    sid = next(c for c in dm.columns if dm[c].astype(str).str.match(r"OAS3\d{4}$").mean() > 0.5)
    sex_col = find_col(dm, ["sex", "gender", "m/f"], ("gender", "sex"))
    edu_col = find_col(dm, ["educ", "education", "edu"], ("educ",))
    apoe_col = find_col(dm, ["apoe"], ("apoe",))
    print(f"demographics: subject '{sid}', sex '{sex_col}', education '{edu_col}', APOE '{apoe_col}'")
    keep = {sid: "subject_id"}
    for c, n in ((sex_col, "sex"), (edu_col, "educ"), (apoe_col, "apoe")):
        if c:
            keep[c] = n
    dm = dm[list(keep)].rename(columns=keep).drop_duplicates("subject_id")
    if "sex" in dm:   # OASIS-3 codes gender 1 = male, 2 = female; keep text if already text
        dm["sex"] = dm.sex.map({1: "Male", 2: "Female", "1": "Male", "2": "Female"}).fillna(dm.sex)
    sel = sel.merge(dm, on="subject_id", how="left")

sel.to_csv(a.out_table, index=False)
# download script reads one ID per line, no header (its loop reads the whole file)
Path(a.out_ids).write_text("\n".join(todo.session) + "\n")

print(f"\nparticipants with a matched MR session: {len(sel)}")
print("CDR counts:", sel.cdr.value_counts().sort_index().to_dict())
print("labels (0=CN, 1=CDR 0.5, 2=CDR>=1):", sel.label.value_counts().sort_index().to_dict())
print(f"MR-to-clinical gap (days): median {sel.gap_days.abs().median():.0f}, max {sel.gap_days.abs().max()}")
if "manufacturer" in sel:
    print("scanners (manufacturer, field strength):",
          sel.groupby(["manufacturer", "field_strength"]).size().sort_values(ascending=False).head(6).to_dict())
print(f"wrote {a.out_ids} ({len(todo)} session IDs to download) and {a.out_table}")
