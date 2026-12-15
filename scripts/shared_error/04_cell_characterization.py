"""Characterize prediction difficulty across cells, accessibility, cell types and donor groups."""

import os
import numpy as np
import pandas as pd
import anndata

from scipy.stats import spearmanr
from pathlib import Path


MODELS = ["pre", "post", "scbasset"]

OUT_DIR = Path(os.environ.get("ANALYSIS_DIR", "results/error_analysis_test"))

df = pd.read_csv(
    OUT_DIR / "per_cell_metrics.csv"
)

mean_cols = [
    "scbasset_mean",
    "pre_mean",
    "post_mean"
]

# Keep cells with valid AUROC for all models
n_before = len(df)

df = df.dropna(subset=mean_cols).copy()

print("Number of valid cells:", len(df))
print("Excluded cells:", n_before - len(df))


# 1. Overall performance

print("\nPer-cell AUROC summary:")

print(df[mean_cols].describe().to_string())


# 2. Correlation between models

print("\nSpearman correlation matrix:")

corr = df[mean_cols].corr(method="spearman")

print(corr.round(4))


# 3. Shared hardest cells

k = int(0.10 * len(df))

hard = {
    model: set(
        df.nsmallest(k, f"{model}_mean")["cell_index"]
    )
    for model in MODELS
}

overlap = pd.DataFrame(
    index=MODELS,
    columns=MODELS,
    dtype=float
)

for m1 in MODELS:
    for m2 in MODELS:

        overlap.loc[m1, m2] = (
            len(hard[m1] & hard[m2]) / k
        )

shared_all = set.intersection(*hard.values())

df["shared_hard"] = df["cell_index"].isin(shared_all)

print("\nHardest cells overlap (%):")
print((100 * overlap).round(2))

print("\nHardest cells per model:", k)
print("Shared across all three:", len(shared_all))

print(
    "Three-way overlap:",
    round(100 * len(shared_all) / k, 2),
    "%"
)


# 4. Performance on scBasset's hardest cells

hard_cnn = df[
    df["cell_index"].isin(hard["scbasset"])
]

print("\nPerformance on scBasset's hardest cells:")

print(hard_cnn[mean_cols].mean().round(4))

for model in ["pre", "post"]:

    gain = (
        hard_cnn[f"{model}_mean"]
        - hard_cnn["scbasset_mean"]
    )

    print(f"\n{model} vs scBasset:")
    print("Mean gain:", round(gain.mean(), 4))
    print("Median gain:", round(gain.median(), 4))
    print("Fraction improved:", round((gain > 0).mean(), 4))


# 5. Accessibility vs performance

print("\nAccessibility vs model performance:")

for model in MODELS:

    rho, _ = spearmanr(
        df["accessibility"],
        df[f"{model}_mean"]
    )

    print(f"{model}: rho = {rho:.4f}")


# 6. Performance by accessibility quintile

df["accessibility_group"] = pd.qcut(
    df["accessibility"],
    q=5,
    duplicates="drop"
)

summary = df.groupby(
    "accessibility_group",
    observed=True
).agg(
    n_cells=("cell_index", "count"),
    mean_accessibility=("accessibility", "mean"),
    scbasset_auroc=("scbasset_mean", "mean"),
    pre_auroc=("pre_mean", "mean"),
    post_auroc=("post_mean", "mean"),
    pre_gain=("pre_gain", "mean"),
    post_gain=("post_gain", "mean"),
    posttraining_gain=("posttraining_gain", "mean"),
    n_shared_hard=("shared_hard", "sum"),
    fraction_shared_hard=("shared_hard", "mean")
)

print("\nPerformance by accessibility group:")
print(summary.to_string())


# 7. Characterize shared hardest cells

print("\nAccessibility of shared hardest cells:")

print(
    df.groupby("shared_hard")["accessibility"]
    .describe()
    .to_string()
)

print("\nTotal detected peaks in shared hardest cells:")

print(
    df.groupby("shared_hard")["n_accessible_peaks_total"]
    .describe()
    .to_string()
)


# 8. Partial Spearman correlation

cols = mean_cols + ["accessibility"]

corr = df[cols].corr(method="spearman")

print("\nPartial Spearman correlations:")

for i, m1 in enumerate(MODELS):

    for m2 in MODELS[i + 1:]:

        x = f"{m1}_mean"
        y = f"{m2}_mean"
        z = "accessibility"

        r_xy = corr.loc[x, y]
        r_xz = corr.loc[x, z]
        r_yz = corr.loc[y, z]

        partial = (
            (r_xy - r_xz * r_yz)
            / np.sqrt(
                (1 - r_xz**2) *
                (1 - r_yz**2)
            )
        )

        print(
            f"{m1} vs {m2}: "
            f"raw={r_xy:.4f}, "
            f"partial={partial:.4f}"
        )


# 9. Save characterization results

summary.to_csv(
    OUT_DIR / "cell_accessibility_summary.csv"
)

overlap.to_csv(
    OUT_DIR / "cell_hardest_overlap.csv"
)


# Attach cell-type and donor metadata before writing the final table.

ad = anndata.read_h5ad(
    "data/raw/buenrostro/buen_ad_sc.h5ad",
    backed="r"
)

metadata = ad.obs[["label", "batch"]].copy()

metadata["cell_id"] = metadata.index.astype(str)

metadata = metadata.reset_index(drop=True)

ad.file.close()

df = df.merge(
    metadata,
    on="cell_id",
    how="left",
    validate="one_to_one"
)

assert df["label"].notna().all()
assert df["batch"].notna().all()

print("\nCell type counts:")
print(df["label"].value_counts())

print("\nBatch counts:")
print(df["batch"].value_counts())

celltype_summary = df.groupby(
    "label",
    observed=True
).agg(
    n_cells=("cell_index", "count"),
    mean_accessibility=("accessibility", "mean"),
    scbasset_auroc=("scbasset_mean", "mean"),
    pre_auroc=("pre_mean", "mean"),
    post_auroc=("post_mean", "mean"),
    pre_gain=("pre_gain", "mean"),
    post_gain=("post_gain", "mean"),
    posttraining_gain=("posttraining_gain", "mean"),
    n_shared_hard=("shared_hard", "sum"),
    fraction_shared_hard=("shared_hard", "mean")
)

celltype_summary = celltype_summary.sort_values(
    "post_gain",
    ascending=False
)

print("\nPerformance by cell type:")
print(celltype_summary.round(4).to_string())

overall_hard_fraction = df["shared_hard"].mean()

celltype_summary["expected_hard"] = (
    celltype_summary["n_cells"]
    * overall_hard_fraction
)

celltype_summary["hard_enrichment"] = (
    celltype_summary["fraction_shared_hard"]
    / overall_hard_fraction
)

print("\nShared hardest cell enrichment:")

print(
    celltype_summary[
        [
            "n_cells",
            "n_shared_hard",
            "expected_hard",
            "fraction_shared_hard",
            "hard_enrichment"
        ]
    ]
    .sort_values("hard_enrichment", ascending=False)
    .round(4)
    .to_string()
)

print("\nCell type vs batch:")

print(
    pd.crosstab(
        df["label"],
        df["batch"]
    ).to_string()
)

batch_summary = df.groupby(
    "batch",
    observed=True
).agg(
    n_cells=("cell_index", "count"),
    mean_accessibility=("accessibility", "mean"),
    scbasset_auroc=("scbasset_mean", "mean"),
    pre_auroc=("pre_mean", "mean"),
    post_auroc=("post_mean", "mean"),
    post_gain=("post_gain", "mean"),
    fraction_shared_hard=("shared_hard", "mean")
)

print("\nPerformance by batch:")
print(batch_summary.round(4).to_string())

celltype_summary.to_csv(
    OUT_DIR / "celltype_summary.csv"
)

batch_summary.to_csv(
    OUT_DIR / "batch_summary.csv"
)

df.to_csv(
    OUT_DIR / "per_cell_characterized.csv",
    index=False
)
