"""Compute and verify per-peak and per-cell AUROC across all three models and seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import anndata
import h5py

from sklearn.metrics import roc_auc_score


# ==========================================
# 1. Configuration
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["val", "test"],
    required=True
)

args = parser.parse_args()
SPLIT = args.split

MODELS = ["pre", "post", "scbasset"]

SEEDS = {
    "pre": [0, 1, 2],
    "post": [0, 1, 2],
    "scbasset": [0, 1, 42]
}

OUT_DIR = Path(
    f"results/error_analysis_{SPLIT}"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_run_dir(model, seed):

    if model == "scbasset":
        return Path(f"results/scbasset_chrom_seed{seed}")

    return Path(f"results/error_{model}_seed{seed}")


# ==========================================
# 2. Load ground truth
# ==========================================

ad = anndata.read_h5ad(
    "data/raw/buenrostro/buen_ad_sc.h5ad"
)

with h5py.File(
    "data/processed/splits_chrom.h5", "r"
) as f:

    split_ids = f[f"{SPLIT}_ids"][:]

Y = (
    ad.X[:, split_ids].T.toarray() > 0
).astype(np.uint8)

n_peaks, n_cells = Y.shape

print(f"\nSplit: {SPLIT}")
print("Ground truth shape:", Y.shape)


# ==========================================
# 3. Identify valid observations
# ==========================================

peak_counts = Y.sum(axis=1)
cell_counts = Y.sum(axis=0)

valid_peaks = (
    (peak_counts > 0) &
    (peak_counts < n_cells)
)

valid_cells = (
    (cell_counts > 0) &
    (cell_counts < n_peaks)
)

print(f"Valid peaks: {valid_peaks.sum()}/{n_peaks}")
print(f"Valid cells: {valid_cells.sum()}/{n_cells}")


# ==========================================
# 4. Initialize dataframes
# ==========================================

peak_df = pd.DataFrame({
    "peak_id": ad.var_names[split_ids],
    "peak_index": split_ids,
    "accessibility": Y.mean(axis=1)
})

cell_df = pd.DataFrame({
    "cell_id": ad.obs_names.to_numpy(),
    "cell_index": np.arange(n_cells),
    "accessibility": Y.mean(axis=0),
    "n_accessible_peaks": cell_counts
})

cell_df["n_accessible_peaks_total"] = np.asarray(
    (ad.X > 0).sum(axis=1)
).ravel()


# ==========================================
# 5. AUROC functions
# ==========================================

def compute_peak_auroc(Y, pred):

    scores = np.full(Y.shape[0], np.nan)

    for i in np.flatnonzero(valid_peaks):

        scores[i] = roc_auc_score(
            Y[i],
            pred[i]
        )

    return scores


def compute_cell_auroc(Y, pred):

    scores = np.full(Y.shape[1], np.nan)

    for j in np.flatnonzero(valid_cells):

        scores[j] = roc_auc_score(
            Y[:, j],
            pred[:, j]
        )

    return scores


# ==========================================
# 6. Retrieve reference metrics
# ==========================================

def get_reference_metrics(folder, model):

    if SPLIT == "test" and model != "scbasset":

        with open(folder / "test_metrics.json") as f:
            return json.load(f)

    with open(folder / "metrics.json") as f:
        return json.load(f)[SPLIT]


# ==========================================
# 7. Process all models and seeds
# ==========================================

summary = []

for model in MODELS:

    for seed in SEEDS[model]:

        folder = get_run_dir(model, seed)

        print(f"\nProcessing {model}, seed {seed}")

        pred = np.load(
            folder / f"{SPLIT}_pred.npy"
        )

        ids = np.load(
            folder / f"{SPLIT}_ids.npy"
        )

        # Prediction sanity checks
        assert np.array_equal(ids, split_ids)
        assert pred.shape == Y.shape
        assert np.isfinite(pred).all()
        assert ((pred >= 0) & (pred <= 1)).all()

        print("Prediction shape:", pred.shape)
        print("Prediction dtype:", pred.dtype)

        # Verify saved cell IDs when available
        cell_ids_path = folder / "cell_ids.npy"

        if cell_ids_path.exists():

            saved_cell_ids = np.load(
                cell_ids_path,
                allow_pickle=True
            )

            assert np.array_equal(
                saved_cell_ids.astype(str),
                ad.obs_names.to_numpy().astype(str)
            )

        # Compute both metrics
        peak_scores = compute_peak_auroc(Y, pred)
        cell_scores = compute_cell_auroc(Y, pred)

        peak_df[f"{model}_seed{seed}"] = peak_scores
        cell_df[f"{model}_seed{seed}"] = cell_scores

        # Verify against reference metrics
        reference = get_reference_metrics(
            folder, model
        )

        computed = {
            "per_peak_auroc": np.nanmean(peak_scores),
            "per_cell_auroc": np.nanmean(cell_scores)
        }

        for metric, value in computed.items():

            expected = reference[metric]

            print(
                f"{metric}: "
                f"computed={value:.6f}, "
                f"expected={expected:.6f}"
            )

            assert np.isclose(
                value,
                expected,
                atol=1e-6,
                rtol=0
            ), f"Metric mismatch: {model}, {seed}, {metric}"

        summary.append({
            "model": model,
            "seed": seed,
            **computed
        })

        del pred

    # Aggregate across seeds
    cols = [
        f"{model}_seed{s}"
        for s in SEEDS[model]
    ]

    for df in [peak_df, cell_df]:

        df[f"{model}_mean"] = df[cols].mean(axis=1)
        df[f"{model}_std"] = df[cols].std(axis=1)


# ==========================================
# 8. Compute performance gains
# ==========================================

for df in [peak_df, cell_df]:

    df["pre_gain"] = (
        df["pre_mean"] - df["scbasset_mean"]
    )

    df["post_gain"] = (
        df["post_mean"] - df["scbasset_mean"]
    )

    df["posttraining_gain"] = (
        df["post_mean"] - df["pre_mean"]
    )

# Maintain compatibility with previous peak scripts
peak_df["delta_auroc"] = peak_df["posttraining_gain"]


# ==========================================
# 9. Save results
# ==========================================

peak_df.to_csv(
    OUT_DIR / "per_peak_metrics.csv",
    index=False
)

cell_df.to_csv(
    OUT_DIR / "per_cell_metrics.csv",
    index=False
)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUT_DIR / "model_metrics.csv",
    index=False
)


# ==========================================
# 10. Print summary
# ==========================================

mean_cols = [
    "scbasset_mean",
    "pre_mean",
    "post_mean"
]

print("\nMean performance across seeds:")

print(
    summary_df.groupby("model")[
        ["per_peak_auroc", "per_cell_auroc"]
    ].agg(["mean", "std"]).round(6)
)

for level, df in [
    ("Peak", peak_df),
    ("Cell", cell_df)
]:

    print(f"\n{level}-level analysis")

    print("\nMissing AUROC values:")
    print(df[mean_cols].isna().sum())

    valid_df = df.dropna(subset=mean_cols)

    print(
        f"Observations with valid AUROC "
        f"for all models: {len(valid_df)}/{len(df)}"
    )

    print("\nSpearman correlation matrix:")
    print(
        valid_df[mean_cols]
        .corr(method="spearman")
        .round(4)
    )

print(f"\nAll results saved to {OUT_DIR}")
