"""Contribution 2 (part 2): zero-shot transfer of the ADNI-trained heads to an external cohort.

Step A - build a manifest (OASIS-1 from its CSV; OASIS-3 from 00c's selected-sessions table):
    python 09_external_zero_shot.py manifest --cohort oasis3 --data_dir ~/thesis/data/oasis3 \
        --sessions oasis3_selected_sessions.csv --out manifest_oasis3.csv
    python 09_external_zero_shot.py manifest --cohort oasis1 \
        --data_dir ~/thesis/data/oasis1 --clinical ~/thesis/data/oasis1/oasis_cross-sectional.csv \
        --out manifest_oasis1.csv
Step B - embed with the SAME settings as ADNI (Otsu mask):
    python 04_extract_embeddings.py --manifest manifest_oasis1.csv --out embeddings_oasis1_otsu --mask otsu
Step C - apply every saved ADNI fold model (all seeds), average them, and score:
    python 09_external_zero_shot.py predict --manifest manifest_oasis1.csv \
        --tokens embeddings_oasis1_otsu/tokens --models "runs/abmil2_3class_otsu_seed*_fold*.pt" \
        --task 3class --adni_preds preds/abmil2_3class_otsu_ensemble.csv
    (CN vs AD: --task cn_ad with the cn_ad models; OASIS-1 then keeps only CDR 0 and CDR >= 1)

Labels from CDR: 0 -> CN, 0.5 -> "MCI-like" (very mild dementia), >= 1 -> AD.
Only participants aged >= 60 with a CDR rating are kept.
Output: preds/zeroshot_<cohort>_<model>.csv (07/08 compatible) and a printed comparison with ADNI.
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
mp = sub.add_parser("manifest")
mp.add_argument("--cohort", choices=["oasis1", "oasis3"], default="oasis1")
mp.add_argument("--data_dir", required=True)
mp.add_argument("--clinical", default=None, help="OASIS-1: oasis_cross-sectional.csv")
mp.add_argument("--sessions", default=None, help="OASIS-3: oasis3_selected_sessions.csv from 00c")
mp.add_argument("--run", default="mpr-1", help="which raw T1 run to use per session")
mp.add_argument("--min_age", type=float, default=60)
mp.add_argument("--out", default="manifest_oasis1.csv")
pp = sub.add_parser("predict")
pp.add_argument("--manifest", required=True)
pp.add_argument("--tokens", required=True)
pp.add_argument("--models", required=True, help='glob in quotes, e.g. "runs/abmil2_3class_otsu_seed*_fold*.pt"')
pp.add_argument("--task", choices=["3class", "cn_ad"], required=True)
pp.add_argument("--adni_preds", default=None, help="ADNI cross-validated preds of the same model, for the gap")
pp.add_argument("--n_boot", type=int, default=2000)
a = ap.parse_args()

# ===================================================================== manifest
if a.cmd == "manifest" and a.cohort == "oasis3":
    root = Path(a.data_dir).expanduser()
    t = pd.read_csv(Path(a.sessions).expanduser())
    # Pick one T1w per session. Prefer (1) full head coverage (>= 150 mm on every axis, read
    # from the header only), (2) a single-echo file over one echo of a multi-echo scan,
    # (3) the lowest run number. Partial-coverage scans can crash the encoder.
    import gzip, struct

    def coverage_mm(p):
        """Smallest field of view (mm) over the 3 axes, from the NIfTI-1 header (no extra packages)."""
        try:
            opener = gzip.open if str(p).endswith(".gz") else open
            with opener(p, "rb") as f:
                h = f.read(348)
            end = "<" if struct.unpack("<i", h[:4])[0] == 348 else ">"
            dim = struct.unpack(end + "8h", h[40:56])
            pix = struct.unpack(end + "8f", h[76:108])
            return float(min(dim[k] * abs(pix[k]) for k in (1, 2, 3)))
        except Exception:
            return np.nan            # unreadable header: don't drop it on this basis

    found, partial = {}, []
    for sess in t.session:
        hits = sorted((root / sess).glob("*/*T1w*.nii*"))
        if not hits:
            continue
        cov = {h: coverage_mm(h) for h in hits}
        rank = lambda h: (not (cov[h] >= 150 or np.isnan(cov[h])), "echo-" in h.name, h.name)
        best = sorted(hits, key=rank)[0]
        if cov[best] < 150:
            partial.append(sess)
        found[sess] = str(best.resolve())
    if partial:
        print(f"{len(partial)} sessions have only partial-coverage T1w scans (< 150 mm); dropped: "
              f"{', '.join(partial[:5])}{' ...' if len(partial) > 5 else ''}")
        for s in partial:
            found.pop(s)
    # if a previous manifest exists, list sessions whose chosen scan changed (re-embed those)
    old = Path(a.out)
    if old.exists():
        prev = pd.read_csv(old).set_index("image_id").scan_path.to_dict()
        changed = [s for s, p in found.items() if s in prev and prev[s] != p]
        Path("oasis3_changed_sessions.txt").write_text("\n".join(changed) + ("\n" if changed else ""))
        print(f"{len(changed)} sessions now use a different T1w file than in the old manifest "
              f"(listed in oasis3_changed_sessions.txt)")
    t = t[t.session.isin(found)].copy()
    t["scan_path"] = t.session.map(found)
    t["image_id"] = t.session
    t = t[(t.age.isna() | (t.age >= a.min_age)) & (t.label >= 0)]
    for c in ("sex", "educ", "apoe"):
        if c not in t:
            t[c] = np.nan
    keep = ["subject_id", "image_id", "scan_path", "label", "cdr", "age", "sex", "educ", "apoe", "gap_days",
            "manufacturer", "field_strength"]
    t[[c for c in keep if c in t]].to_csv(a.out, index=False)
    print(f"OASIS-3: {len(found)} selected sessions have a T1w scan on disk; kept {len(t)} (age >= {a.min_age:g})")
    print("CDR counts:", t.cdr.value_counts().sort_index().to_dict())
    print("labels (0=CN CDR 0, 1=CDR 0.5, 2=CDR>=1):", t.label.value_counts().sort_index().to_dict())
    print(f"wrote {a.out}")
    raise SystemExit

if a.cmd == "manifest":
    assert a.clinical, "OASIS-1 needs --clinical"
    root = Path(a.data_dir).expanduser()
    scans = {}
    for p in sorted(root.rglob(f"*_{a.run}_anon.img")) + sorted(root.rglob(f"*_{a.run}_anon.nii*")):
        m = re.search(r"(OAS1_\d{4}_MR\d)", p.name)
        if m and m.group(1) not in scans:
            scans[m.group(1)] = str(p.resolve())
    assert scans, f"no *_{a.run}_anon.img found under {root}"
    print(f"found {len(scans)} sessions with a {a.run} scan")

    c = pd.read_csv(Path(a.clinical).expanduser())
    norm = {k.lower().replace("/", "").replace(" ", ""): k for k in c.columns}
    col = lambda *n: next((norm[x] for x in n if x in norm), None)
    cid, cage, ccdr, csex, cedu, cmmse = (col("id"), col("age"), col("cdr"), col("mf", "sex", "gender"),
                                          col("educ", "education"), col("mmse"))
    assert cid and cage and ccdr, f"need ID, Age and CDR columns, got {list(c.columns)}"
    c = c.rename(columns={cid: "image_id", cage: "age", ccdr: "cdr"})
    c = c[c.image_id.isin(scans)]
    # keep one session per subject (MR1), the reliability re-scans are MR2
    c["subject_id"] = c.image_id.str.extract(r"(OAS1_\d{4})")[0]
    c = c.sort_values("image_id").drop_duplicates("subject_id")
    n0 = len(c)
    c = c[(c.age >= a.min_age) & c.cdr.notna()].copy()
    print(f"kept {len(c)} of {n0} subjects (age >= {a.min_age:g} with a CDR rating)")
    c["cdr"] = c.cdr.astype(float)
    c["label"] = np.select([c.cdr == 0, c.cdr == 0.5, c.cdr >= 1], [0, 1, 2], default=-1)
    c = c[c.label >= 0]
    c["scan_path"] = c.image_id.map(scans)
    c["sex"] = c[csex].map({"M": "Male", "F": "Female"}).fillna(c[csex]) if csex else np.nan
    # OASIS-1 education is coded 1-5; approximate years for the 08 subgroup bins
    # (1 < high school, 2 high-school graduate, 3 some college, 4 college graduate, 5 beyond college)
    if cedu:
        c["educ_code"] = c[cedu]
        c["educ"] = c[cedu].map({1: 10, 2: 12, 3: 14, 4: 16, 5: 18})
    else:
        c["educ"] = np.nan
    c["mmse"] = c[cmmse] if cmmse else np.nan
    c["apoe"] = np.nan
    keep = ["subject_id", "image_id", "scan_path", "label", "cdr", "age", "sex", "educ"] + \
           [k for k in ("educ_code", "mmse", "apoe") if k in c]
    c[keep].to_csv(a.out, index=False)
    print(f"wrote {a.out}")
    print("CDR counts:", c.cdr.value_counts().sort_index().to_dict())
    print("labels (0=CN CDR 0, 1=MCI-like CDR 0.5, 2=AD CDR>=1):", c.label.value_counts().sort_index().to_dict())
    raise SystemExit

# ===================================================================== predict
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.nn.utils.rnn import pad_sequence

dev = "cuda" if torch.cuda.is_available() else "cpu"


class GatedABMIL(nn.Module):   # same layout as 06 (v1) and 06b (v2, incl. ordinal)
    def __init__(self, dim, hidden, n_classes, ordinal):
        super().__init__()
        self.ordinal = ordinal
        self.norm = nn.LayerNorm(dim)
        self.V = nn.Linear(dim, hidden); self.U = nn.Linear(dim, hidden); self.w = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(0.0)
        if ordinal:
            self.cls = nn.Linear(dim, 1, bias=False); self.thr = nn.Parameter(torch.zeros(n_classes - 1))
        else:
            self.cls = nn.Linear(dim, n_classes)

    def forward(self, x, mask):
        h = self.norm(x)
        att = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        att = att.masked_fill(~mask, float("-inf")).softmax(1)
        out = self.cls(torch.einsum("bn,bnd->bd", att, h))
        return (out + self.thr) if self.ordinal else out


def load_model(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = obj["state"] if isinstance(obj, dict) and "state" in obj else obj
    ordinal = "thr" in state
    K = state["thr"].shape[0] + 1 if ordinal else state["cls.weight"].shape[0]
    model = GatedABMIL(state["V.weight"].shape[1], state["V.weight"].shape[0], K, ordinal)
    model.load_state_dict(state)
    delta = np.asarray(obj.get("delta") or np.zeros(K - 1)) if (ordinal and isinstance(obj, dict)) else None
    if ordinal and not (isinstance(obj, dict) and obj.get("delta") is not None):
        print(f"  note: {Path(path).name} has no saved cut-offs; using 0 (re-run 06b to save them)")
    agen = obj.get("age_norm") if isinstance(obj, dict) else None
    return model.to(dev).eval(), ordinal, K, delta, agen


m = pd.read_csv(a.manifest)
m = m[[(Path(a.tokens) / f"{i}.pt").exists() for i in m.image_id]].copy()
if a.task == "cn_ad":
    m = m[m.label.isin([0, 2])].copy()
    m["label"] = (m.label == 2).astype(int)
paths = sorted(glob.glob(a.models))
assert paths, f"no models match {a.models}"
print(f"{len(m)} external subjects, {len(paths)} ADNI fold models, on {dev}")

xs = [torch.load(Path(a.tokens) / f"{i}.pt", weights_only=True).float() for i in m.image_id]
ages = m["age"].astype(float).tolist() if "age" in m else [np.nan] * len(m)
all_p, all_c = [], []
with torch.no_grad():
    for path in paths:
        model, ordinal, K, delta, agen = load_model(path)
        if agen is not None:   # same age-normative shift as in training (fitted on ADNI CN subjects)
            B, a0 = torch.tensor(agen["B"]), float(agen["a0"])
            shifts = [B * (a - a0) if np.isfinite(a) else 0.0 for a in ages]
        else:
            shifts = [0.0] * len(xs)
        ps, cs = [], []
        for k in range(0, len(xs), 16):
            chunk = [x - sh for x, sh in zip(xs[k:k + 16], shifts[k:k + 16])]
            lengths = torch.tensor([len(x) for x in chunk])
            x = pad_sequence(chunk, batch_first=True).to(dev)
            mask = (torch.arange(x.shape[1])[None] < lengths[:, None]).to(dev)
            out = model(x, mask).float().cpu().numpy()
            if ordinal:
                s = 1 / (1 + np.exp(-(out + delta)))
                parts = [1 - s[:, :1]] + [s[:, j - 1:j] - s[:, j:j + 1] for j in range(1, s.shape[1])] + [s[:, -1:]]
                p = np.clip(np.concatenate(parts, 1), 0, None); p /= p.sum(1, keepdims=True).clip(1e-9)
                cs.append(s)
            else:
                p = torch.softmax(torch.from_numpy(out), -1).numpy()
            ps.append(p)
        all_p.append(np.concatenate(ps)); all_c.append(np.concatenate(cs) if cs else None)

P = np.mean(all_p, 0)
pred = (np.mean(all_c, 0) > 0.5).sum(1) if ordinal else P.argmax(1)
y = m.label.values
name = Path(paths[0]).name.split("_seed")[0]
cohort = Path(a.manifest).stem.replace("manifest_", "")
out = pd.DataFrame({"subject_id": m.subject_id, "fold": 0, "label": y, "pred": pred,
                    **{f"p{k}": P[:, k] for k in range(P.shape[1])}})
Path("preds").mkdir(exist_ok=True)
out_path = f"preds/zeroshot_{cohort}_{name}.csv"
out.to_csv(out_path, index=False)

rng = np.random.default_rng(0)


def scores(y, pred, P):
    b = balanced_accuracy_score(y, pred)
    try:
        auc = roc_auc_score(y, P[:, 1]) if P.shape[1] == 2 else roc_auc_score(y, P, multi_class="ovr")
    except ValueError:
        auc = np.nan
    return b, auc


b, auc = scores(y, pred, P)
boot = [balanced_accuracy_score(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(a.n_boot))]
lo, hi = np.percentile(boot, [2.5, 97.5])
names = ["CN", "MCI-like", "AD"] if P.shape[1] == 3 else ["CN", "AD"]
print(f"\nZERO-SHOT {cohort} ({name}, {len(paths)} models averaged)")
print(f"  balanced accuracy {b:.3f}  [95% CI {lo:.3f}-{hi:.3f}]   macro AUC {auc:.3f}")
print("  sensitivity:", {n: round(float(np.mean(pred[y == k] == k)), 3) for k, n in enumerate(names) if (y == k).any()})
print("  confusion (rows = true):\n", pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred")))

if a.adni_preds:   # gap = ADNI cross-validated minus external, bootstrap both
    d = pd.read_csv(a.adni_preds)
    pc = sorted([c for c in d.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    ya, ha = d.label.values, (d.pred.values if "pred" in d else d[pc].values.argmax(1))
    ba = balanced_accuracy_score(ya, ha)
    gaps = []
    for _ in range(a.n_boot):
        i, j = rng.integers(0, len(ya), len(ya)), rng.integers(0, len(y), len(y))
        gaps.append(balanced_accuracy_score(ya[i], ha[i]) - balanced_accuracy_score(y[j], pred[j]))
    glo, ghi = np.percentile(gaps, [2.5, 97.5])
    print(f"\n  ADNI (cross-validated) balanced accuracy {ba:.3f}")
    print(f"  generalization gap ADNI minus {cohort}: {ba - b:+.3f}  [95% CI {glo:+.3f} to {ghi:+.3f}]")
print(f"\nsaved {out_path}  (use with 07_evaluate.py and 08_fairness_calibration.py --manifest {a.manifest})")
