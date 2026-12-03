"""AB-MIL head, version 2: steadier stopping, seed ensembling, optional ordinal output,
and a validation-only hyperparameter sweep. (06_train_abmil.py stays as the v1 baseline.)

What is new compared with 06:
  * epoch chosen by SMOOTHED VALIDATION LOSS (mean of the last --smooth epochs), not by a
    single noisy balanced-accuracy value; at least --min_epochs epochs
  * --ordinal: CN < MCI < AD as one severity scale (CORAL-style cumulative logits); the
    cut-offs are tuned on the validation subjects of each fold
  * after all seeds: an ENSEMBLE file that averages the seeds per test subject
  * --sweep: grid over learning rate x dropout on seed 0, printing VALIDATION scores only

Usage:
  # 1) choose lr/dropout on validation only (prints no test numbers)
  python 06b_train_abmil_v2.py --task 3class --tokens embeddings_otsu/tokens --tag _otsu --sweep
  python 06b_train_abmil_v2.py --task 3class --tokens embeddings_otsu/tokens --tag _otsu --sweep --ordinal
  # 2) final runs with the chosen settings, 3 seeds + ensemble
  python 06b_train_abmil_v2.py --task 3class --tokens embeddings_otsu/tokens --tag _otsu --lr 2e-4 --dropout 0.25
  python 06b_train_abmil_v2.py --task 3class --tokens embeddings_otsu/tokens --tag _otsu --lr 2e-4 --dropout 0.25 --ordinal
Outputs: preds/abmil2_<task>[_ord]<tag>_seed<S>.csv, ..._ensemble.csv (for 07_evaluate.py),
         runs/abmil2_..._seed<S>_fold<F>.pt, runs/attn2_..._seed<S>_fold<F>.pt
"""
import argparse
import itertools
import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.nn.utils.rnn import pad_sequence

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--splits", default="splits.csv")
ap.add_argument("--tokens", default="embeddings_otsu/tokens")
ap.add_argument("--task", choices=["3class", "cn_ad"], default="3class")
ap.add_argument("--tag", default="")
ap.add_argument("--ordinal", action="store_true")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--dropout", type=float, default=0.25)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--min_epochs", type=int, default=10)
ap.add_argument("--smooth", type=int, default=5)
ap.add_argument("--patience", type=int, default=20)
ap.add_argument("--sweep", action="store_true")
ap.add_argument("--age_norm", action="store_true",
                help="age-normative correction: per fold, fit how healthy (CN) training subjects' mean "
                     "embedding changes with age, and remove that age trend from every token")
ap.add_argument("--extra_train", default=None,
                help="visit-level manifest (02c); follow-up scans of TRAINING subjects are added to "
                     "training only. Validation and test stay one baseline scan per subject.")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ model
class GatedABMIL(nn.Module):
    def __init__(self, dim, hidden, n_classes, dropout, ordinal):
        super().__init__()
        self.ordinal = ordinal
        self.norm = nn.LayerNorm(dim)
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)
        if ordinal:   # one shared direction + K-1 ordered thresholds: logit_k = w.z + b_k = P(y > k)
            self.cls = nn.Linear(dim, 1, bias=False)
            self.thr = nn.Parameter(torch.linspace(1.0, -1.0, n_classes - 1))
        else:
            self.cls = nn.Linear(dim, n_classes)

    def forward(self, x, mask):
        h = self.norm(x)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        a = a.masked_fill(~mask, float("-inf")).softmax(dim=1)
        z = torch.einsum("bn,bnd->bd", a, h)
        out = self.cls(self.drop(z))
        if self.ordinal:
            out = out + self.thr
        return out, a


def loss_fn(logits, y, class_w, ordinal):
    w = class_w[y]
    if ordinal:
        k = torch.arange(logits.shape[1], device=y.device)
        target = (y[:, None] > k[None]).float()
        per = F.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(1)
    else:
        per = F.cross_entropy(logits, y, reduction="none")
    return (per * w).sum() / w.sum()


def to_probs(logits, ordinal, delta=None):
    """Returns (class probabilities [N,K], hard predictions [N], cumulative probs or None)."""
    if not ordinal:
        p = torch.softmax(torch.as_tensor(logits), -1).numpy()
        return p, p.argmax(1), None
    s = 1 / (1 + np.exp(-(logits + (0 if delta is None else delta))))   # P(y > k), [N, K-1]
    parts = [1 - s[:, :1]] + [s[:, k - 1:k] - s[:, k:k + 1] for k in range(1, s.shape[1])] + [s[:, -1:]]
    p = np.clip(np.concatenate(parts, 1), 0, None)
    p = p / p.sum(1, keepdims=True).clip(1e-9)
    return p, (s > 0.5).sum(1), s


def tune_delta(logits, y):
    """Shift the ordinal cut-offs to maximise validation balanced accuracy (small shifts preferred)."""
    grid = np.linspace(-3, 3, 25)
    best, best_d = -1, np.zeros(logits.shape[1])
    for d in itertools.product(grid, repeat=logits.shape[1]):
        d = np.array(d)
        score = balanced_accuracy_score(y, to_probs(logits, True, d)[1])
        if score > best + 1e-9 or (abs(score - best) <= 1e-9 and np.abs(d).sum() < np.abs(best_d).sum()):
            best, best_d = score, d
    return best_d


# ------------------------------------------------------------------ data
df = pd.read_csv(args.manifest)
df = df[[(Path(args.tokens) / f"{i}.pt").exists() for i in df.image_id]]
if args.task == "cn_ad":
    df = df[df.label.isin([0, 2])].copy()
    df["label"] = (df.label == 2).astype(int)
K = int(df.label.nunique())
splits = pd.read_csv(args.splits)
extra = None
if args.extra_train:
    extra = pd.read_csv(args.extra_train)
    extra = extra[~extra.image_id.isin(df.image_id)]                       # follow-up scans only
    extra = extra[[(Path(args.tokens) / f"{i}.pt").exists() for i in extra.image_id]]
    if args.task == "cn_ad":
        extra = extra[extra.label.isin([0, 2])].copy()
        extra["label"] = (extra.label == 2).astype(int)
    print(f"extra training scans available (follow-up visits): {len(extra)}")
ids = list(df.image_id) + ([] if extra is None else list(extra.image_id))
cache = {i: torch.load(Path(args.tokens) / f"{i}.pt", weights_only=True).half() for i in ids}
name = (f"abmil2_{args.task}{'_ord' if args.ordinal else ''}{'_allvisits' if args.extra_train else ''}"
        f"{'_agenorm' if args.age_norm else ''}{args.tag}")

# ---------- age per scan (needed for --age_norm)
age_of = dict(zip(df.image_id, df.age.astype(float))) if "age" in df else {}
if extra is not None and args.age_norm:   # follow-up age = baseline age + months since screening
    base_age = dict(zip(df.subject_id, df.age.astype(float)))
    vis = extra["visit"].astype(str) if "visit" in extra else pd.Series("sc", index=extra.index)
    months = vis.str.extract(r"m(\d+)", expand=False).astype(float).fillna(0.0)
    for i, sid, mo in zip(extra.image_id, extra.subject_id, months):
        age_of[i] = base_age.get(sid, np.nan) + mo / 12
pooled = {i: v.float().mean(0) for i, v in cache.items()} if args.age_norm else {}
AGE = {"B": None, "a0": 0.0}   # current fold's age trend (set in run_cv)


def fit_age_trend(train_part):
    """Least-squares slope of each embedding dimension on age, healthy (label 0) training subjects only."""
    cn = train_part[train_part.label == 0]
    a = np.array([age_of.get(i, np.nan) for i in cn.image_id])
    ok = np.isfinite(a)
    Z = torch.stack([pooled[i] for i in cn.image_id[ok]]).numpy()
    a = a[ok]; a0 = float(a.mean())
    B = ((a - a0)[:, None] * (Z - Z.mean(0))).sum(0) / ((a - a0) ** 2).sum()
    return torch.tensor(B, dtype=torch.float32), a0


def age_shift(i):
    a = age_of.get(i, np.nan)
    if AGE["B"] is None or not np.isfinite(a):
        return 0.0
    return AGE["B"] * (a - AGE["a0"])
print(f"{name}: {len(cache)} scans, {K} classes, on {dev}")
Path("preds").mkdir(exist_ok=True); Path("runs").mkdir(exist_ok=True)


def make_batch(items):
    xs = [cache[i].float() - age_shift(i) for i, _ in items]
    lengths = torch.tensor([len(x) for x in xs])
    x = pad_sequence(xs, batch_first=True)
    mask = torch.arange(x.shape[1])[None] < lengths[:, None]
    return x.to(dev), mask.to(dev), torch.tensor([l for _, l in items]).to(dev)


@torch.no_grad()
def predict(model, items, class_w):
    model.eval()
    logits, attns, tot, n = [], [], 0.0, 0
    for k in range(0, len(items), args.batch):
        x, m, y = make_batch(items[k:k + args.batch])
        out, a = model(x, m)
        tot += loss_fn(out, y, class_w, args.ordinal).item() * len(y); n += len(y)
        logits.append(out.float().cpu())
        attns += [a[j, :m[j].sum()].cpu() for j in range(len(a))]
    return torch.cat(logits).numpy(), attns, tot / max(n, 1)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def run_cv(seed, lr, dropout, save):
    rows, val_scores, test_scores, epochs = [], [], [], []
    for fold in sorted(splits.fold.unique()):
        seed_all(int(seed * 100 + fold))
        s = splits[splits.fold == fold]
        part = {r: df[df.subject_id.isin(s[s.role == r].subject_id)] for r in ("train", "val", "test")}
        items = {r: list(zip(p.image_id, p.label)) for r, p in part.items()}
        if extra is not None:   # add follow-up scans of this fold's TRAINING subjects only
            ex = extra[extra.subject_id.isin(part["train"].subject_id)]
            items["train"] = items["train"] + list(zip(ex.image_id, ex.label))
            assert not set(ex.subject_id) & (set(part["val"].subject_id) | set(part["test"].subject_id))
        if args.age_norm:
            AGE["B"], AGE["a0"] = fit_age_trend(part["train"])
        counts = np.bincount([l for _, l in items["train"]], minlength=K)
        class_w = torch.tensor(counts.sum() / (K * np.maximum(counts, 1)), dtype=torch.float32, device=dev)

        model = GatedABMIL(768, args.hidden, K, dropout, args.ordinal).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
        hist, states = deque(maxlen=args.smooth), deque(maxlen=args.smooth)
        best, best_state, best_ep, bad = float("inf"), None, 0, 0
        for epoch in range(args.epochs):
            model.train()
            random.shuffle(items["train"])
            for k in range(0, len(items["train"]), args.batch):
                x, m, y = make_batch(items["train"][k:k + args.batch])
                out, _ = model(x, m)
                loss = loss_fn(out, y, class_w, args.ordinal)
                opt.zero_grad(); loss.backward(); opt.step()
            _, _, vloss = predict(model, items["val"], class_w)
            hist.append(vloss)
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            if len(hist) == args.smooth and epoch + 1 >= args.min_epochs:
                sm = float(np.mean(hist))
                if sm < best - 1e-4:
                    best, bad = sm, 0
                    best_state = states[len(states) // 2]          # middle of the smoothing window
                    best_ep = epoch - args.smooth // 2
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
        if best_state is None:
            best_state, best_ep = states[-1], epoch
        model.load_state_dict(best_state)
        epochs.append(best_ep)

        vlog, _, _ = predict(model, items["val"], class_w)
        delta = tune_delta(vlog, part["val"].label.values) if args.ordinal else None
        vp, vpred, _ = to_probs(vlog, args.ordinal, delta)
        val_scores.append(balanced_accuracy_score(part["val"].label, vpred))
        if not save:
            continue

        tlog, attns, _ = predict(model, items["test"], class_w)
        tp, tpred, tcum = to_probs(tlog, args.ordinal, delta)
        test_scores.append(balanced_accuracy_score(part["test"].label, tpred))
        torch.save({"state": best_state, "ordinal": args.ordinal, "K": K,
                    "delta": None if delta is None else np.asarray(delta, dtype=float).tolist(),
                    "hidden": args.hidden, "dropout": dropout,
                    "age_norm": None if AGE["B"] is None else {"B": AGE["B"].tolist(), "a0": AGE["a0"]}},
                   f"runs/{name}_seed{seed}_fold{fold}.pt")
        torch.save(dict(zip(part["test"].image_id, attns)), f"runs/attn2_{name[7:]}_seed{seed}_fold{fold}.pt")
        for j, (sid, y) in enumerate(zip(part["test"].subject_id, part["test"].label)):
            r = {"subject_id": sid, "fold": fold, "label": y, "pred": int(tpred[j]),
                 **{f"p{k}": float(tp[j, k]) for k in range(K)}}
            if tcum is not None:
                r.update({f"c{k}": float(tcum[j, k]) for k in range(K - 1)})
            rows.append(r)
        print(f"  seed {seed} fold {fold}: epoch {best_ep}, val {val_scores[-1]:.3f}, test {test_scores[-1]:.3f}")
    return rows, val_scores, test_scores, epochs


# ------------------------------------------------------------------ sweep (validation only)
if args.sweep:
    print("SWEEP on seed 0 - validation balanced accuracy only (test folds untouched)")
    res = []
    for lr, do in itertools.product([1e-4, 2e-4, 5e-4], [0.1, 0.25]):
        _, v, _, ep = run_cv(0, lr, do, save=False)
        res.append({"lr": lr, "dropout": do, "val_bal_acc": np.mean(v), "val_sd": np.std(v),
                    "median_epoch": int(np.median(ep))})
        print(f"  lr {lr:g}  dropout {do}:  val {np.mean(v):.3f} ± {np.std(v):.3f}  (median epoch {int(np.median(ep))})")
    r = pd.DataFrame(res).sort_values("val_bal_acc", ascending=False)
    r.to_csv(f"preds/sweep_{name}.csv", index=False)
    b = r.iloc[0]
    print(f"\nbest on validation: --lr {b.lr:g} --dropout {b.dropout}   (saved preds/sweep_{name}.csv)")
    raise SystemExit

# ------------------------------------------------------------------ final runs + ensemble
all_rows = []
for seed in args.seeds:
    rows, v, t, ep = run_cv(seed, args.lr, args.dropout, save=True)
    pd.DataFrame(rows).to_csv(f"preds/{name}_seed{seed}.csv", index=False)
    all_rows += [dict(r, seed=seed) for r in rows]
    print(f"{name} seed {seed}: val {np.mean(v):.3f}, TEST balanced acc {np.mean(t):.3f} ± {np.std(t):.3f}")

if len(args.seeds) > 1:
    d = pd.DataFrame(all_rows)
    pcols = [f"p{k}" for k in range(K)]
    ccols = [c for c in d.columns if c.startswith("c") and c[1:].isdigit()]
    e = d.groupby(["subject_id", "fold", "label"])[pcols + ccols].mean().reset_index()
    e["pred"] = (e[ccols].values > 0.5).sum(1) if args.ordinal else e[pcols].values.argmax(1)
    e.to_csv(f"preds/{name}_ensemble.csv", index=False)
    per_fold = [balanced_accuracy_score(g.label, g.pred) for _, g in e.groupby("fold")]
    print(f"{name} ENSEMBLE of {len(args.seeds)} seeds: TEST balanced acc "
          f"{np.mean(per_fold):.3f} ± {np.std(per_fold):.3f}   -> preds/{name}_ensemble.csv")
