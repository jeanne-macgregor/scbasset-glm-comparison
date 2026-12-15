"""Generate test predictions from saved NTv3 heads; verify validation predictions first."""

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

# ==========================================
# 1. Prediction function
# ==========================================

@torch.no_grad()
def predict(ids, batch_size=1024):

    predictions = []

    for i in range(0, len(ids), batch_size):

        batch_ids = ids[i:i + batch_size]

        xb = torch.from_numpy(X[batch_ids]).to(dev)

        probs = torch.sigmoid(model(xb))

        predictions.append(probs.cpu().numpy())

    return np.concatenate(predictions, axis=0)


# ==========================================
# 2. Verify existing validation predictions
# ==========================================

saved_val = np.load(
    f"{args.run_dir}/val_pred.npy"
)

saved_val_ids = np.load(
    f"{args.run_dir}/val_ids.npy"
)

assert np.array_equal(saved_val_ids, va)

pred_val = predict(va)

assert pred_val.shape == saved_val.shape

max_diff = np.max(
    np.abs(pred_val - saved_val)
)

mean_diff = np.mean(
    np.abs(pred_val - saved_val)
)

print(f"\nRun: {args.run_dir}")
print(f"Validation shape: {pred_val.shape}")
print(f"Maximum prediction difference: {max_diff:.8f}")
print(f"Mean prediction difference: {mean_diff:.8f}")

assert np.allclose(
    pred_val,
    saved_val,
    atol=1e-5,
    rtol=1e-5
), "Reconstructed validation predictions do not match!"

print("Validation prediction check passed.")


# ==========================================
# 3. Verify labels and cell ordering
# ==========================================

ad = anndata.read_h5ad(cfg["ad_file"])

saved_cell_ids = np.load(
    f"{args.run_dir}/cell_ids.npy",
    allow_pickle=True
)

assert np.array_equal(
    saved_cell_ids.astype(str),
    ad.obs_names.to_numpy().astype(str)
), "Cell ordering mismatch!"

assert ad.n_vars == N

assert len(np.intersect1d(tr, te)) == 0
assert len(np.intersect1d(va, te)) == 0

print("Cell ordering and split checks passed.")


# ==========================================
# 4. Verify validation AUROC
# ==========================================

def evaluate_auroc(Y, pred):

    cell_scores = [
        roc_auc_score(Y[:, j], pred[:, j])
        for j in range(Y.shape[1])
        if 0 < Y[:, j].sum() < Y.shape[0]
    ]

    peak_scores = [
        roc_auc_score(Y[i], pred[i])
        for i in range(Y.shape[0])
        if 0 < Y[i].sum() < Y.shape[1]
    ]

    return {
        "per_cell_auroc": float(np.mean(cell_scores)),
        "per_peak_auroc": float(np.mean(peak_scores))
    }


Y_val = (
    ad.X[:, va].T.toarray() > 0
).astype(np.uint8)

val_metrics = evaluate_auroc(Y_val, pred_val)

for metric, computed in val_metrics.items():

    expected = cfg["val"][metric]

    print(
        f"Validation {metric}: "
        f"computed={computed:.6f}, "
        f"expected={expected:.6f}"
    )

    assert np.isclose(
        computed,
        expected,
        atol=1e-6,
        rtol=0
    ), f"Validation metric mismatch: {metric}"

print("Validation metric checks passed.")


# ==========================================
# 5. Generate test predictions
# ==========================================

print("\nGenerating test predictions...")

pred_test = predict(te).astype(np.float32)

assert pred_test.shape == (len(te), ad.n_obs)
assert np.isfinite(pred_test).all()
assert ((pred_test >= 0) & (pred_test <= 1)).all()

np.save(
    f"{args.run_dir}/test_pred.npy",
    pred_test
)

np.save(
    f"{args.run_dir}/test_ids.npy",
    te
)

print(f"Test prediction shape: {pred_test.shape}")
print(f"Test prediction dtype: {pred_test.dtype}")


# ==========================================
# 6. Compute reference test metrics
# ==========================================

Y_test = (
    ad.X[:, te].T.toarray() > 0
).astype(np.uint8)

test_metrics = evaluate_auroc(
    Y_test,
    pred_test
)

print("\nTest metrics:")

for metric, value in test_metrics.items():
    print(f"{metric}: {value:.6f}")

with open(
    f"{args.run_dir}/test_metrics.json", "w"
) as f:
    json.dump(test_metrics, f, indent=2)

print("\nTest prediction generation complete.")
