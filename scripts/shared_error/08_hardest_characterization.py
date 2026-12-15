"""Characterize shared hardest observations and adjusted cell-type enrichment."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

OUT_DIR = Path(os.environ.get("ANALYSIS_DIR", "results/error_analysis_test"))

peak_df = pd.read_csv(
    OUT_DIR / "per_peak_metrics.csv"
)

celltypes = pd.read_csv(
    OUT_DIR / "celltype_summary.csv"
)

MODELS = ["pre", "post", "scbasset"]
peak_df = peak_df.dropna(subset=[f"{m}_mean" for m in MODELS]).copy()

# Identify shared hardest peaks
k = int(0.10 * len(peak_df))

hard = {
    m: set(
        peak_df.nsmallest(k, f"{m}_mean")["peak_index"]
    )
    for m in MODELS
}

shared = set.intersection(*hard.values())

peak_df["shared_hard"] = (
    peak_df["peak_index"].isin(shared)
)

# Group peaks by accessibility
peak_df["group"] = pd.qcut(
    peak_df["accessibility"],
    q=5,
    duplicates="drop"
)

peak_summary = peak_df.groupby(
    "group", observed=True
).agg(
    fraction_hard=("shared_hard", "mean"),
    n_peaks=("peak_index", "count")
)

# Sort cell types
celltypes = celltypes.sort_values(
    "fraction_shared_hard",
    ascending=True
)

# Create figure
fig, axes = plt.subplots(
    1, 2,
    figsize=(8, 3),
    gridspec_kw={"width_ratios": [1, 1.3]}
)

# Panel A: Peak accessibility
ax = axes[0]

x = np.arange(len(peak_summary))

bars = ax.bar(
    x,
    100 * peak_summary["fraction_hard"],
    color="#5489bc"
)

ax.bar_label(
    bars,
    fmt="%.1f",
    fontsize=8,
    padding=2
)

ax.axhline(
    100 * peak_df["shared_hard"].mean(),
    color="#d38a48",
    linestyle="--",
    linewidth=1
)

ax.set_xticks(x, [f"Q{i+1}" for i in x])
ax.set_xlabel("Peak accessibility quintile")
ax.set_ylabel("Shared hardest peaks (%)")
ax.set_title("A. Peak accessibility")
ax.set_ylim(0, 10.5)

# Panel B: Cell types
ax = axes[1]

colors = [
    "#5489bc" if label in ["HSC", "MPP", "CMP"]
    else "#AAAAAA"
    for label in celltypes["label"]
]

bars = ax.barh(
    celltypes["label"],
    100 * celltypes["fraction_shared_hard"],
    color=colors
)

ax.bar_label(
    bars,
    fmt="%.1f",
    fontsize=8,
    padding=2
)

overall = (
    celltypes["n_shared_hard"].sum()
    / celltypes["n_cells"].sum()
)

ax.axvline(
    100 * overall,
    color="#d38a48",
    linestyle="--",
    linewidth=1
)

ax.set_xlim(0, 10)
ax.set_xlabel("Shared hardest cells (%)")
ax.set_title("B. Cell type")

# Formatting
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)

fig.tight_layout()

fig.savefig(
    OUT_DIR / "hardest_characterization.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)

cell_df = pd.read_csv(
    OUT_DIR / "per_cell_characterized.csv"
)

# Group cells by observed accessibility
cell_df["accessibility_group"] = pd.qcut(
    cell_df["accessibility"],
    q=5,
    duplicates="drop"
)

# Probability of being shared hardest
# within each accessibility quintile
cell_df["expected_hard"] = (
    cell_df.groupby(
        "accessibility_group",
        observed=True
    )["shared_hard"].transform("mean")
)

# Summarize by cell type
adjusted = cell_df.groupby("label").agg(
    n_cells=("cell_id", "count"),
    observed_hard=("shared_hard", "sum"),
    expected_adjusted=("expected_hard", "sum")
)

# Unadjusted expectation
overall_rate = cell_df["shared_hard"].mean()

adjusted["expected_unadjusted"] = (
    adjusted["n_cells"] * overall_rate
)

# Compare enrichment before and after adjustment
adjusted["raw_enrichment"] = (
    adjusted["observed_hard"]
    / adjusted["expected_unadjusted"]
)

adjusted["adjusted_enrichment"] = (
    adjusted["observed_hard"]
    / adjusted["expected_adjusted"]
)

adjusted = adjusted.sort_values(
    "adjusted_enrichment",
    ascending=False
)

print("\nAccessibility-adjusted cell type enrichment:")
print(adjusted.round(3).to_string())


# Joint adjustment for donor and accessibility
cell_df["expected_hard_joint"] = (
    cell_df.groupby(
        ["batch", "accessibility_group"],
        observed=True
    )["shared_hard"].transform("mean")
)

joint_expected = cell_df.groupby("label")[
    "expected_hard_joint"
].sum()

adjusted["expected_joint"] = joint_expected

adjusted["joint_enrichment"] = (
    adjusted["observed_hard"]
    / adjusted["expected_joint"].replace(0, np.nan)
)

print("\nCell type enrichment adjusted for accessibility and donor:")

print(
    adjusted[[
        "n_cells",
        "observed_hard",
        "raw_enrichment",
        "adjusted_enrichment",
        "expected_joint",
        "joint_enrichment"
    ]].round(3).to_string()
)

adjusted.to_csv(
    OUT_DIR / "celltype_adjusted_enrichment.csv"
)

plot_df = adjusted.sort_values(
    "adjusted_enrichment",
    ascending=True
)

fig, ax = plt.subplots(figsize=(5, 3.5))

y = np.arange(len(plot_df))
height = 0.23

ax.barh(
    y - height,
    plot_df["raw_enrichment"],
    height,
    color="#BBBBBB",
    label="Unadjusted"
)

ax.barh(
    y,
    plot_df["adjusted_enrichment"],
    height,
    color="#5489bc",
    label="Accessibility-adjusted"
)

ax.barh(
    y + height,
    plot_df["joint_enrichment"],
    height,
    color="#d38a48",
    label="Accessibility + donor"
)

ax.axvline(
    1,
    color="black",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(y, plot_df.index)
ax.set_xlabel("Enrichment (observed / expected)")
ax.set_title("Shared hardest cells by cell type")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    frameon=False,
    fontsize=8
)

fig.tight_layout()

fig.savefig(
    OUT_DIR / "celltype_adjusted_enrichment.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)
