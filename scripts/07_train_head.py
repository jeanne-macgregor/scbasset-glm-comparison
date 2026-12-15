"""Train a scBasset-style head on frozen NTv3 embeddings."""
import argparse
import json
import os
import time

import anndata
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--emb", default="data/processed/ntv3_100M_pre_1536.h5")
p.add_argument("--feature", default="final_mean")  # final_mean, final_bins, layer_1..6
p.add_argument("--pool", default="mean", choices=["mean", "bins7"])
p.add_argument("--ad_file", default="data/raw/buenrostro/buen_ad_sc.h5ad")
p.add_argument("--split_file", default="data/processed/splits_chrom.h5")
p.add_argument("--out_dir", default="results/v0_seed0")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--control", default="none", choices=["none", "random"])
p.add_argument("--monitor", default="val", choices=["val", "train"])
p.add_argument("--patience", type=int, default=20)
p.add_argument("--epochs", type=int, default=1000)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--bottleneck", type=int, default=32)
p.add_argument("--adapter", type=int, default=0)  # adapter hidden size, 0 = off
p.add_argument("--eval_test", action="store_true")  # only for the final run
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_features(path, name, pool, chunk=10000):
    # Read in chunks (float16 on disk) and pool to (N, positions, D)
    out = []
    with h5py.File(path, "r") as f:
        d = f[name]
        for i in range(0, d.shape[0], chunk):
            x = d[i : i + chunk].astype(np.float32)
            if x.ndim == 3 and pool == "mean":
                x = x.mean(axis=1)
            elif x.ndim == 3 and pool == "bins7":
                n, P, D = x.shape
                assert P % 7 == 0, f"{P} positions cannot be split into 7 bins"
                x = x.reshape(n, 7, P // 7, D).mean(axis=2)
            out.append(x)
    X = np.concatenate(out)
    return X[:, None, :] if X.ndim == 2 else X


# Features
X = load_features(args.emb, args.feature, args.pool)
if args.control == "random":
    X = np.random.default_rng(1234).standard_normal(X.shape).astype(np.float32)
N, P, D = X.shape

# Splits
with h5py.File(args.split_file, "r") as f:
    tr, va, te = f["train_ids"][:], f["val_ids"][:], f["test_ids"][:]

# Standardize each feature with train-peak statistics only
mu = X[tr].mean(axis=(0, 1))
sd = X[tr].std(axis=(0, 1)) + 1e-6
X = (X - mu) / sd

# Labels: peaks x cells, 0/1
ad = anndata.read_h5ad(args.ad_file)
Y = (ad.X.T.toarray() > 0).astype(np.uint8)
n_cells = Y.shape[1]
print(f"features {X.shape}, labels {Y.shape}, train {len(tr)}, val {len(va)}, test {len(te)}")

Xg = torch.from_numpy(X).to(dev)
Yg = torch.from_numpy(Y).to(dev)


class Head(nn.Module):
    # Same layer order as scBasset after its conv tower, plus an optional adapter
    def __init__(self, P, D, n_cells, bottleneck, adapter=0):
        super().__init__()
        self.act = nn.GELU()
        self.adapter = None
        if adapter > 0:
            # Residual bottleneck adapter applied to each position; zero-init so it starts as identity
            self.adapter = nn.Sequential(
                nn.LayerNorm(D), nn.Linear(D, adapter), nn.GELU(),
                nn.Dropout(0.1), nn.Linear(adapter, D))
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)
        self.proj = nn.Linear(D, 256, bias=False)
        self.bn1 = nn.BatchNorm1d(256, momentum=0.1)  # Keras momentum 0.9
        self.dense = nn.Linear(P * 256, bottleneck, bias=False)
        self.bn2 = nn.BatchNorm1d(bottleneck, momentum=0.1)
        self.drop = nn.Dropout(0.2)
        self.final = nn.Linear(bottleneck, n_cells)  # weight = cell embeddings
        for m in [self.proj, self.dense, self.final]:
            nn.init.kaiming_normal_(m.weight)  # he_normal, as in scBasset

    def forward(self, x):
        if self.adapter is not None:
            x = x + self.adapter(x)
        B, P, _ = x.shape
        h = self.bn1(self.proj(self.act(x)).reshape(B * P, -1)).reshape(B, -1)
        h = self.drop(self.bn2(self.dense(self.act(h))))
        return self.final(self.act(h))


model = Head(P, D, n_cells, args.bottleneck, args.adapter).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.95, 0.9995))
loss_fn = nn.BCEWithLogitsLoss()
print("trainable params:", sum(q.numel() for q in model.parameters()))


def update_hist(prob, y, pos, neg):
    # Per-cell 200-bin score histograms, like Keras AUC(multi_label=True)
    n = prob.shape[1]
    b = (prob * 199).long().clamp(0, 199)
    idx = (torch.arange(n, device=prob.device) * 200 + b).flatten()
    y = y.flatten().bool()
    pos += torch.bincount(idx[y], minlength=n * 200).view(n, 200).double()
    neg += torch.bincount(idx[~y], minlength=n * 200).view(n, 200).double()


def hist_auc(pos, neg):
    # Mean of per-cell AUCs, skipping cells with only one class
    below = torch.cumsum(neg, 1) - neg
    num = (pos * (below + 0.5 * neg)).sum(1)
    den = pos.sum(1) * neg.sum(1)
    ok = den > 0
    return (num[ok] / den[ok]).mean().item()

@torch.no_grad()
def predict(ids, bs=1024):
    model.eval()
    out = [torch.sigmoid(model(Xg[ids[i : i + bs]])) for i in range(0, len(ids), bs)]
    return torch.cat(out)


history, best, best_epoch, wait = [], -1.0, 0, 0
tr_t = torch.from_numpy(tr).to(dev)
for epoch in range(args.epochs):
    t0 = time.time()
    model.train()
    pos = torch.zeros(n_cells, 200, device=dev, dtype=torch.float64)
    neg = torch.zeros(n_cells, 200, device=dev, dtype=torch.float64)
    perm = tr_t[torch.randperm(len(tr_t), device=dev)]
    total = 0.0
    for i in range(0, len(perm), args.batch):
        idx = perm[i : i + args.batch]
        logits = model(Xg[idx])
        y = Yg[idx].float()
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
        update_hist(torch.sigmoid(logits.detach()), y, pos, neg)
    train_auc = hist_auc(pos, neg)

    pv = predict(va)
    pos, neg = torch.zeros_like(pos), torch.zeros_like(neg)
    update_hist(pv, Yg[va].float(), pos, neg)
    val_auc = hist_auc(pos, neg)

    history.append(dict(epoch=epoch, loss=total / len(tr), train_auc=train_auc, val_auc=val_auc))
    score = val_auc if args.monitor == "val" else train_auc
    if score > best + 1e-6:
        best, best_epoch, wait = score, epoch, 0
        torch.save(model.state_dict(), f"{args.out_dir}/model.pt")
    else:
        wait += 1
    print(f"epoch {epoch:4d}  loss {total / len(tr):.4f}  train_auc {train_auc:.4f}  "
          f"val_auc {val_auc:.4f}  {time.time() - t0:.1f}s", flush=True)
    if wait >= args.patience:
        break

pd.DataFrame(history).to_csv(f"{args.out_dir}/history.csv", index=False)
model.load_state_dict(torch.load(f"{args.out_dir}/model.pt"))
np.save(f"{args.out_dir}/cell_embeddings.npy", model.final.weight.detach().cpu().numpy())
# Validation predictions (peaks x cells, same row order as val_ids) for error analysis
np.save(f"{args.out_dir}/val_pred.npy", predict(va).cpu().numpy().astype(np.float16))
np.save(f"{args.out_dir}/val_ids.npy", va)
# Validation predictions (peaks x cells, same row order as val_ids) for error analysis
np.save(f"{args.out_dir}/val_pred.npy",
        predict(va).cpu().numpy())
np.save(f"{args.out_dir}/val_ids.npy", va)

# Test predictions
if args.eval_test:
    np.save(f"{args.out_dir}/test_pred.npy",
            predict(te).cpu().numpy())
    np.save(f"{args.out_dir}/test_ids.npy", te)

# Cell ordering
np.save(f"{args.out_dir}/cell_ids.npy",
        ad.obs_names.to_numpy(dtype=str))

def evaluate(ids):
    # Exact per-cell and per-peak metrics, skipping rows/columns with one class only
    prob = predict(ids).cpu().numpy()
    y = Y[ids]
    cells = [j for j in range(n_cells) if 0 < y[:, j].sum() < len(ids)]
    peaks = [i for i in range(len(ids)) if 0 < y[i].sum() < n_cells]
    return dict(
        per_cell_auroc=float(np.mean([roc_auc_score(y[:, j], prob[:, j]) for j in cells])),
        per_cell_auprc=float(np.mean([average_precision_score(y[:, j], prob[:, j]) for j in cells])),
        per_peak_auroc=float(np.mean([roc_auc_score(y[i], prob[i]) for i in peaks])),
        per_peak_auprc=float(np.mean([average_precision_score(y[i], prob[i]) for i in peaks])),
    )


metrics = dict(vars(args), best_epoch=best_epoch, val=evaluate(va))
if args.eval_test:
    metrics["test"] = evaluate(te)
json.dump(metrics, open(f"{args.out_dir}/metrics.json", "w"), indent=2)
print(json.dumps(metrics["val"], indent=2))