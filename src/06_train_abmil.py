"""Gated-attention MIL (AB-MIL) head on frozen NeuroVFM token embeddings.

Usage:
    python 06_train_abmil.py --manifest manifest.csv --splits splits.csv \
        --tokens embeddings/tokens --seeds 0 1 2 --lr 2e-4 --dropout 0.25

Writes:
    preds/abmil_3class_seed<S>.csv          test-fold probabilities (for 07_evaluate.py)
    runs/abmil_seed<S>_fold<F>.pt           trained head weights (reuse for OASIS-3)
    runs/attn_seed<S>_fold<F>.pt            per-test-scan attention weights over tokens
Pure PyTorch (no flash-attn), so it runs on any GPU or even CPU.
"""
import argparse
import random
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
ap.add_argument("--tokens", default="embeddings/tokens")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--dropout", type=float, default=0.25)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--patience", type=int, default=15)
ap.add_argument("--task", choices=["3class", "cn_ad"], default="3class")
ap.add_argument("--tag", default="", help="suffix for output names, e.g. _full for embeddings_full")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"


class GatedABMIL(nn.Module):
    """Ilse et al. 2018 gated attention pooling + linear classifier."""

    def __init__(self, dim=768, hidden=256, n_classes=3, dropout=0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(dim, n_classes)

    def forward(self, x, mask):                      # x [B, N, D], mask [B, N] True = real token
        h = self.norm(x)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)   # [B, N]
        a = a.masked_fill(~mask, float("-inf")).softmax(dim=1)
        z = torch.einsum("bn,bnd->bd", a, h)
        return self.cls(self.drop(z)), a


def load_tokens(ids):
    return {i: torch.load(Path(args.tokens) / f"{i}.pt").half() for i in ids}  # fp16 in RAM


def make_batch(items, cache):
    xs = [cache[i].float() for i, _ in items]
    lengths = torch.tensor([len(x) for x in xs])
    x = pad_sequence(xs, batch_first=True)
    mask = torch.arange(x.shape[1])[None] < lengths[:, None]
    y = torch.tensor([lab for _, lab in items])
    return x.to(dev), mask.to(dev), y.to(dev)


@torch.no_grad()
def predict(model, items, cache):
    model.eval()
    probs, attns = [], []
    for k in range(0, len(items), args.batch):
        x, m, _ = make_batch(items[k:k + args.batch], cache)
        logits, a = model(x, m)
        probs.append(logits.softmax(-1).cpu())
        attns += [a[j, :m[j].sum()].cpu() for j in range(len(a))]
    return torch.cat(probs).numpy(), attns


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


df = pd.read_csv(args.manifest)
df = df[[(Path(args.tokens) / f"{i}.pt").exists() for i in df.image_id]]
if args.task == "cn_ad":
    df = df[df.label.isin([0, 2])].copy()
    df["label"] = (df.label == 2).astype(int)
args.n_classes = int(df.label.nunique())
name = f"abmil_{args.task}{args.tag}"
splits = pd.read_csv(args.splits)
cache = load_tokens(df.image_id)
print(f"loaded tokens for {len(cache)} scans on {dev}")
Path("preds").mkdir(exist_ok=True); Path("runs").mkdir(exist_ok=True)

for seed in args.seeds:
    rows, fold_scores = [], []
    for fold in sorted(splits.fold.unique()):
        set_seed(int(seed * 100 + fold))
        s = splits[splits.fold == fold]
        part = {r: df[df.subject_id.isin(s[s.role == r].subject_id)] for r in ("train", "val", "test")}
        items = {r: list(zip(p.image_id, p.label)) for r, p in part.items()}

        counts = np.bincount(part["train"].label, minlength=args.n_classes)
        class_w = torch.tensor(counts.sum() / (args.n_classes * np.maximum(counts, 1)),
                               dtype=torch.float32, device=dev)

        model = GatedABMIL(hidden=args.hidden, n_classes=args.n_classes, dropout=args.dropout).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        best, best_state, bad = -1, None, 0
        for epoch in range(args.epochs):
            model.train()
            random.shuffle(items["train"])
            for k in range(0, len(items["train"]), args.batch):
                x, m, y = make_batch(items["train"][k:k + args.batch], cache)
                logits, _ = model(x, m)
                loss = F.cross_entropy(logits, y, weight=class_w)
                opt.zero_grad(); loss.backward(); opt.step()
            pv, _ = predict(model, items["val"], cache)
            score = balanced_accuracy_score(part["val"].label, pv.argmax(1))
            if score > best:
                best, bad = score, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, f"runs/{name}_seed{seed}_fold{fold}.pt")

        pt, attns = predict(model, items["test"], cache)
        torch.save(dict(zip(part["test"].image_id, attns)), f"runs/attn_{args.task}{args.tag}_seed{seed}_fold{fold}.pt")
        test_ba = balanced_accuracy_score(part["test"].label, pt.argmax(1))
        fold_scores.append(test_ba)
        print(f"seed {seed} fold {fold}: best val {best:.3f} (epoch {epoch - bad}), test {test_ba:.3f}")
        for sid, y, p in zip(part["test"].subject_id, part["test"].label, pt):
            rows.append({"subject_id": sid, "fold": fold, "label": y,
                         **{f"p{k}": p[k] for k in range(args.n_classes)}})
    pd.DataFrame(rows).to_csv(f"preds/{name}_seed{seed}.csv", index=False)
    print(f"{name} seed {seed}: test balanced acc {np.mean(fold_scores):.3f} ± {np.std(fold_scores):.3f}")
