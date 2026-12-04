"""Save chr16 predictions from an already-trained head, without retraining."""
import argparse
import json

import anndata
import h5py
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--run_dir", required=True)
args = p.parse_args()
cfg = json.load(open(f"{args.run_dir}/metrics.json"))  # settings saved by 07
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_features(path, name, pool, chunk=10000):
    # Same as 07_train_head.py
    out = []
    with h5py.File(path, "r") as f:
        d = f[name]
        for i in range(0, d.shape[0], chunk):
            x = d[i : i + chunk].astype(np.float32)
            if x.ndim == 3 and pool == "mean":
                x = x.mean(axis=1)
            elif x.ndim == 3 and pool == "bins7":
                n, P, D = x.shape
                x = x.reshape(n, 7, P // 7, D).mean(axis=2)
            out.append(x)
    X = np.concatenate(out)
    return X[:, None, :] if X.ndim == 2 else X

class Head(nn.Module):
    # Same as 07_train_head.py, including the optional adapter
    def __init__(self, P, D, n_cells, bottleneck, adapter=0):
        super().__init__()
        self.act = nn.GELU()
        self.adapter = None
        if adapter > 0:
            self.adapter = nn.Sequential(
                nn.LayerNorm(D), nn.Linear(D, adapter), nn.GELU(),
                nn.Dropout(0.1), nn.Linear(adapter, D))
        self.proj = nn.Linear(D, 256, bias=False)
        self.bn1 = nn.BatchNorm1d(256, momentum=0.1)
        self.dense = nn.Linear(P * 256, bottleneck, bias=False)
        self.bn2 = nn.BatchNorm1d(bottleneck, momentum=0.1)
        self.drop = nn.Dropout(0.2)
        self.final = nn.Linear(bottleneck, n_cells)

    def forward(self, x):
        if self.adapter is not None:
            x = x + self.adapter(x)
        B, P, _ = x.shape
        h = self.bn1(self.proj(self.act(x)).reshape(B * P, -1)).reshape(B, -1)
        h = self.drop(self.bn2(self.dense(self.act(h))))
        return self.final(self.act(h))

# Rebuild inputs exactly as in training (same features, control, standardization)
X = load_features(cfg["emb"], cfg["feature"], cfg["pool"])
if cfg["control"] == "random":
    X = np.random.default_rng(1234).standard_normal(X.shape).astype(np.float32)
with h5py.File(cfg["split_file"], "r") as f:
    tr, va, te = f["train_ids"][:], f["val_ids"][:], f["test_ids"][:]
X = (X - X[tr].mean(axis=(0, 1))) / (X[tr].std(axis=(0, 1)) + 1e-6)
N, P, D = X.shape

state = torch.load(f"{args.run_dir}/model.pt", map_location=dev) 
model = Head(P, D, state["final.weight"].shape[0], cfg["bottleneck"], cfg.get("adapter", 0)).to(dev)
model.load_state_dict(state)
model.eval()

with torch.no_grad():
    xv = torch.from_numpy(X[va]).to(dev)
    pred = torch.cat([torch.sigmoid(model(xv[i : i + 1024])) for i in range(0, len(va), 1024)])
pred = pred.cpu().numpy()
np.save(f"{args.run_dir}/val_pred.npy", pred.astype(np.float16))
np.save(f"{args.run_dir}/val_ids.npy", va)
with torch.no_grad():
    xt = torch.from_numpy(X[te]).to(dev)
    pt = torch.cat([torch.sigmoid(model(xt[i : i + 1024])) for i in range(0, len(te), 1024)])
np.save(f"{args.run_dir}/test_pred.npy", pt.cpu().numpy().astype(np.float16))
np.save(f"{args.run_dir}/test_ids.npy", te)

# Sanity check: should match per_cell_auroc in metrics.json
Y = (anndata.read_h5ad(cfg["ad_file"]).X.T.toarray()[va] > 0).astype(np.uint8)
cells = [j for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(va)]
auc = np.mean([roc_auc_score(Y[:, j], pred[:, j]) for j in cells])
print(f"{args.run_dir}: per-cell AUROC {auc:.4f} (metrics.json: {cfg['val']['per_cell_auroc']:.4f})")
