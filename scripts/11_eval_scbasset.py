
"""Evaluate the trained scBasset CNN."""

import argparse
import json
from pathlib import Path

import anndata
import h5py
import numpy as np
import tensorflow as tf
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

from scbasset.utils import make_model, generator, get_cell_embedding

# Arguments
p = argparse.ArgumentParser()
p.add_argument("--input_folder", default="data/processed/scbasset_chrom")
p.add_argument("--run_dir", default="results/scbasset_chrom_seed42")
p.add_argument("--ad_file", default="data/raw/buenrostro/buen_ad_sc.h5ad")
p.add_argument("--split_file", default="data/processed/splits_chrom.h5")
p.add_argument("--bottleneck", type=int, default=32)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--eval_test", action="store_true")
args = p.parse_args()

folder = Path(args.input_folder)
run_dir = Path(args.run_dir)

# GPU configuration
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

# Verify cell ordering
ad_raw = anndata.read_h5ad(args.ad_file)
ad_processed = anndata.read_h5ad(folder / "ad.h5ad")

assert np.array_equal(
    ad_raw.obs_names.values,
    ad_processed.obs_names.values
), "Cell ordering differs!"

n_cells = ad_raw.n_obs
print(f"Cell ordering verified: {n_cells} cells")

# Reconstruct model and load trained weights
model = make_model(args.bottleneck, n_cells, show_summary=False)
model.load_weights(str(run_dir / "best_model.h5"))
print("Best checkpoint loaded successfully")

# Extract cell embeddings
emb = get_cell_embedding(model)
assert emb.shape == (n_cells, args.bottleneck)
np.save(run_dir / "cell_embeddings.npy", emb)
print("Cell embeddings saved:", emb.shape)

# Evaluation
def evaluate(split):
    print(f"\nEvaluating {split} set...", flush=True)

    seq_file = folder / f"{split}_seqs.h5"
    m = sparse.load_npz(folder / f"m_{split}.npz").tocsr()

    # Verify peak ordering
    with h5py.File(folder / "splits.h5", "r") as f:
        ids = f[f"{split}_ids"][:]

    with h5py.File(args.split_file, "r") as f:
        raw_ids = f[f"{split}_ids"][:]

    assert np.array_equal(
        ad_processed.var_names.values[ids],
        ad_raw.var_names.values[raw_ids]
    ), f"Peak ordering differs for {split}!"

    print("Peak ordering verified")

    # Verify accessibility labels
    y = (m.toarray() > 0).astype(np.uint8)
    y_raw = (ad_raw.X[:, raw_ids].T.toarray() > 0).astype(np.uint8)

    assert np.array_equal(y, y_raw), "Labels differ!"
    print("Accessibility labels verified")
    del y_raw

    with h5py.File(seq_file, "r") as f:
        assert f["X"].shape[0] == m.shape[0]

    # Generate predictions
    ds = tf.data.Dataset.from_generator(
        generator(str(seq_file), m),
        output_signature=(
            tf.TensorSpec(shape=(1344, 4), dtype=tf.int8),
            tf.TensorSpec(shape=(n_cells,), dtype=tf.int8),
        )
    ).batch(args.batch).prefetch(tf.data.AUTOTUNE)

    prob = model.predict(ds, verbose=1)

    assert prob.shape == y.shape
    print("Prediction matrix:", prob.shape)

    # Save predictions and original peak indices for downstream analyses
    np.save(run_dir / f"{split}_pred.npy", prob.astype(np.float32))
    np.save(run_dir / f"{split}_ids.npy", raw_ids)

    # Exclude single-class cells and peaks
    cells = [
        j for j in range(n_cells)
        if 0 < y[:, j].sum() < len(y)
    ]

    peaks = [
        i for i in range(len(y))
        if 0 < y[i].sum() < n_cells
    ]

    # Same metrics as Sumin's 07_train_head.py
    print("Computing exact AUROC and AUPRC...", flush=True)

    return dict(
        per_cell_auroc=float(np.mean([
            roc_auc_score(y[:, j], prob[:, j])
            for j in cells
        ])),
        per_cell_auprc=float(np.mean([
            average_precision_score(y[:, j], prob[:, j])
            for j in cells
        ])),
        per_peak_auroc=float(np.mean([
            roc_auc_score(y[i], prob[i])
            for i in peaks
        ])),
        per_peak_auprc=float(np.mean([
            average_precision_score(y[i], prob[i])
            for i in peaks
        ])),
    )

# Evaluate validation and optionally test
metrics = dict(vars(args), val=evaluate("val"))

if args.eval_test:
    metrics["test"] = evaluate("test")

# Save results
with open(run_dir / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
