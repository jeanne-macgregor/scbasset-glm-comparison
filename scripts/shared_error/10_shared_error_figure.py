"""Create the final shared-error figure from cached metrics and analytical overlap summaries."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# --------------------------------------------------
# Configuration
# --------------------------------------------------

OUT_DIR = Path(os.environ.get("ANALYSIS_DIR", "results/error_analysis_test"))

COLORS = {
    "pre": "#5489bc",
    "post": "#d38a48",
    "all": "#888888",
}

MODELS = ["pre_mean", "post_mean", "scbasset_mean"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
})


# --------------------------------------------------
# Compute rank agreement and hardest-set overlap
# --------------------------------------------------

comparisons = {
    "pre": ["pre_mean", "scbasset_mean"],
    "post": ["post_mean", "scbasset_mean"],
    "all": MODELS,
}

correlations = {}
overlaps = {}

# Reuse the analytical overlap summary and rank correlations from steps 05 and 07.
thresholds = pd.read_csv(OUT_DIR / "overlap_thresholds.csv")
comparison_names = {
    "pre": "pre vs scbasset",
    "post": "post vs scbasset",
    "all": "pre vs post vs scbasset",
}

for level, level_key in [("Peaks", "peak"), ("Cells", "cell")]:
    corr = pd.read_csv(OUT_DIR / f"{level_key}_rank_correlations.csv", index_col=0)
    correlations[level] = {
        "pre": corr.loc["pre_mean", "scbasset_mean"],
        "post": corr.loc["post_mean", "scbasset_mean"],
    }
    subset = thresholds.loc[
        (thresholds["level"] == level_key)
        & np.isclose(thresholds["threshold"], 0.10)
    ].set_index("comparison")
    overlaps[level] = {
        name: {
            "observed": float(subset.loc[comparison, "observed_pct"]),
            "expected": float(subset.loc[comparison, "matched_pct"]),
        }
        for name, comparison in comparison_names.items()
    }

# --------------------------------------------------
# Figure
# --------------------------------------------------

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(12, 4.8),
    gridspec_kw={"width_ratios": [1, 1.7]},
)

levels = ["Peaks", "Cells"]
x = np.arange(len(levels))

# --------------------------------------------------
# Rank agreement
# --------------------------------------------------

width = 0.30

for model, offset in [
    ("pre", -width / 2),
    ("post", width / 2),
]:
    values = [
        correlations[level][model]
        for level in levels
    ]

    bars = ax1.bar(
        x + offset,
        values,
        width=width,
        color=COLORS[model],
    )

    ax1.bar_label(
        bars,
        fmt="%.2f",
        padding=4,
        fontsize=10,
    )

ax1.set_xticks(x, levels)
ax1.set_ylim(0, 1.08)
ax1.set_yticks(np.arange(0, 1.01, 0.2))
ax1.set_ylabel("Spearman rank correlation")

ax1.set_title(
    "Rank agreement with scBasset",
    fontsize=12,
    fontweight="normal",
    pad=12,
)

# --------------------------------------------------
# Hardest 10% overlap
# --------------------------------------------------

width = 0.115
offsets = [-0.27, 0, 0.27]

for model, offset in zip(comparisons, offsets):

    observed = [
        overlaps[level][model]["observed"]
        for level in levels
    ]

    expected = [
        overlaps[level][model]["expected"]
        for level in levels
    ]

    bars_obs = ax2.bar(
        x + offset - width / 2,
        observed,
        width=width,
        color=COLORS[model],
    )

    bars_exp = ax2.bar(
        x + offset + width / 2,
        expected,
        width=width,
        facecolor="white",
        edgecolor=COLORS[model],
        hatch="////",
        linewidth=1.2,
    )

    ax2.bar_label(
        bars_obs,
        fmt="%.1f",
        padding=3,
        fontsize=10,
    )

    ax2.bar_label(
        bars_exp,
        fmt="%.1f",
        padding=3,
        fontsize=9,
    )

ax2.set_xticks(x, levels)
ax2.set_xlim(-0.55, 1.55)
ax2.set_ylim(0, 90)
ax2.set_ylabel("Hardest 10% overlap (%)")

ax2.set_title(
    "Shared prediction difficulty",
    fontsize=12,
    fontweight="normal",
    pad=12,
)

# --------------------------------------------------
# Shared styling
# --------------------------------------------------

for ax in [ax1, ax2]:
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# --------------------------------------------------
# Single shared legend
# --------------------------------------------------

handles = [
    Patch(
        facecolor=COLORS["pre"],
        label="Pre-trained NTv3 vs. scBasset",
    ),
    Patch(
        facecolor=COLORS["post"],
        label="Post-trained NTv3 vs. scBasset",
    ),
    Patch(
        facecolor=COLORS["all"],
        label="All three models",
    ),
    Patch(
        facecolor="white",
        edgecolor="0.4",
        hatch="////",
        label="Accessibility-matched chance",
    ),
]

fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.02),
    ncol=2,
    frameon=False,
    fontsize=10,
    columnspacing=2.5,
)

fig.tight_layout(rect=[0, 0.14, 1, 1])

# --------------------------------------------------
# Save
# --------------------------------------------------

path = OUT_DIR / "shared_error_analysis.png"
fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Saved: {path}")

plt.close(fig)
