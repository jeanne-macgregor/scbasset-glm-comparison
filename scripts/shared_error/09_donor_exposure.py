"""Compare model agreement and performance by NTv3 post-training donor exposure."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

OUT_DIR = Path(os.environ.get("ANALYSIS_DIR", "results/error_analysis_test"))

df = pd.read_csv(
    OUT_DIR / "per_cell_characterized.csv"
)

COLS = ["scbasset_mean", "pre_mean", "post_mean"]

# These groups refer to exposure during NTv3 post-training only.
# They are not held-out cells for the downstream prediction head.
seen_donors = {"BM0106", "BM0828", "BM1077", "BM1137", "BM1214"}
assert set(df["batch"]) == seen_donors | {"other"}
seen = df[df["batch"].isin(seen_donors)]
unseen = df[df["batch"] == "other"]

assert len(seen) == 1943
assert len(unseen) == 91

groups = {
    "All cells": df,
    "Seen donors": seen,
    "Other": unseen,
    "Seen MEPs": seen[seen["label"] == "MEP"],
    "Other MEPs": unseen[unseen["label"] == "MEP"],
    "Other monocytes": unseen[unseen["label"] == "mono"]
}

# ==========================================
# 1. DONOR EXPOSURE ANALYSIS
# ==========================================

results = []

for name, subset in groups.items():

    corr = subset[COLS].corr(method="spearman")
    means = subset[COLS].mean()

    pre_corr = corr.loc["pre_mean", "scbasset_mean"]
    post_corr = corr.loc["post_mean", "scbasset_mean"]

    print(f"\n{name} ({len(subset)} cells)")

    print("\nMean AUROC:")
    print(means.round(4))

    print("\nSpearman correlations:")
    print(corr.round(4))

    results.append({
        "group": name,
        "n_cells": len(subset),
        "scbasset_auroc": means["scbasset_mean"],
        "pre_auroc": means["pre_mean"],
        "post_auroc": means["post_mean"],
        "pre_cnn_corr": pre_corr,
        "post_cnn_corr": post_corr,
        "correlation_gain": post_corr - pre_corr,
        "performance_gain": (
            means["post_mean"] - means["scbasset_mean"]
        )
    })

summary = pd.DataFrame(results)

print("\nSummary:")
print(summary.round(4).to_string(index=False))

summary.to_csv(
    OUT_DIR / "donor_exposure_summary.csv",
    index=False
)

# ==========================================
# 2. FIGURES
# ==========================================

plot_df = summary[
    summary["group"] != "All cells"
].reset_index(drop=True)

labels = [
    f"{name}\n(n={n})"
    for name, n in zip(
        plot_df["group"], plot_df["n_cells"]
    )
]

x = np.arange(len(plot_df))

colors = {
    "scbasset": "#999999",
    "pre": "#5489bc",
    "post": "#d38a48"
}

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))

# Panel A: Agreement with scBasset

ax = axes[0]
w = 0.32

ax.bar(
    x - w/2,
    plot_df["pre_cnn_corr"],
    w,
    label="Pre NTv3",
    color=colors["pre"]
)

ax.bar(
    x + w/2,
    plot_df["post_cnn_corr"],
    w,
    label="Post NTv3",
    color=colors["post"]
)

ax.set_ylabel("Spearman correlation")
ax.set_title("A. Agreement with scBasset")
ax.set_ylim(0, 1.05)
ax.set_xticks(x, labels)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8)

# Panel B: Prediction performance

ax = axes[1]
w = 0.24

for offset, model, label in [
    (-w, "scbasset", "scBasset"),
    (0, "pre", "Pre NTv3"),
    (w, "post", "Post NTv3")
]:
    ax.bar(
        x + offset,
        plot_df[f"{model}_auroc"],
        w,
        label=label,
        color=colors[model]
    )

ax.set_ylabel("Mean per-cell AUROC")
ax.set_title("B. Prediction performance")
ax.set_ylim(0, 1.05)
ax.set_xticks(x, labels)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=7)

# Formatting

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.15)

handles, legend_labels = (
    axes[1].get_legend_handles_labels()
)

fig.legend(
    handles,
    legend_labels,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=10
)

fig.tight_layout(rect=[0, 0.10, 1, 1])

fig.savefig(
    OUT_DIR / "donor_exposure.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)

print("\nDonor exposure analysis complete.")
