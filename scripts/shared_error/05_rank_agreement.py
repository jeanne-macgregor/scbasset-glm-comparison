"""Compute raw, partial and accessibility-stratified Spearman rank agreement and figures."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

OUT_DIR = Path(os.environ.get("ANALYSIS_DIR", "results/error_analysis_test"))

MODELS = ["scbasset", "pre", "post"]
COLS = [f"{m}_mean" for m in MODELS]
LABELS = ["scBasset", "Pre NTv3", "Post NTv3"]

peak_df = pd.read_csv(
    OUT_DIR / "per_peak_metrics.csv"
)

cell_df = pd.read_csv(
    OUT_DIR / "per_cell_metrics.csv"
)

datasets = {
    "Peak": peak_df,
    "Cell": cell_df
}

raw_corr = {}
adjusted_corr = {}

for level, df in datasets.items():

    corr = df[
        COLS + ["accessibility"]
    ].corr(method="spearman")

    raw_corr[level] = corr.loc[COLS, COLS]

    partial = pd.DataFrame(
        np.eye(3),
        index=COLS,
        columns=COLS
    )

    for x in COLS:
        for y in COLS:

            r_xy = corr.loc[x, y]
            r_xz = corr.loc[x, "accessibility"]
            r_yz = corr.loc[y, "accessibility"]

            partial.loc[x, y] = (
                (r_xy - r_xz * r_yz)
                / np.sqrt(
                    (1 - r_xz**2)
                    * (1 - r_yz**2)
                )
            )

    adjusted_corr[level] = partial

    print(f"\n{level} raw correlations:")
    print(raw_corr[level].round(4))

    print(f"\n{level} adjusted correlations:")
    print(adjusted_corr[level].round(4))
    raw_corr[level].to_csv(OUT_DIR / f"{level.lower()}_rank_correlations.csv")
    adjusted_corr[level].to_csv(OUT_DIR / f"{level.lower()}_partial_correlations.csv")

fig, axes = plt.subplots(
    1, 2,
    figsize=(9, 4),
    layout="constrained"
)

for ax, level in zip(axes, ["Peak", "Cell"]):

    matrix = raw_corr[level].to_numpy()

    im = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0.5,
        vmax=1.0
    )

    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)

    ax.set_title(
        f"{level}-level AUROC",
        fontsize=13,
        fontweight="bold"
    )

    for i in range(3):
        for j in range(3):

            value = matrix[i, j]

            ax.text(
                j, i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=15,
                color="white" if value > 0.8
                else "black"
            )

fig.colorbar(
    im,
    ax=axes,
    shrink=0.8,
    label="Spearman correlation"
)

fig.savefig(
    OUT_DIR / "difficulty_correlations.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.5))

comparisons = [
    ("Peak", "pre_mean", "Peak: Pre vs CNN"),
    ("Peak", "post_mean", "Peak: Post vs CNN"),
    ("Cell", "pre_mean", "Cell: Pre vs CNN"),
    ("Cell", "post_mean", "Cell: Post vs CNN")
]

raw_values = []
adjusted_values = []
labels = []

for level, model, label in comparisons:

    raw_values.append(
        raw_corr[level].loc[model, "scbasset_mean"]
    )

    adjusted_values.append(
        adjusted_corr[level].loc[
            model, "scbasset_mean"
        ]
    )

    labels.append(label)

y = np.arange(len(labels))

ax.scatter(
    raw_values,
    y - 0.10,
    label="Raw",
    marker="o",
    s=65
)

ax.scatter(
    adjusted_values,
    y + 0.10,
    label="Accessibility-adjusted",
    marker="s",
    s=65
)

for i in range(len(labels)):
    ax.plot(
        [raw_values[i], adjusted_values[i]],
        [y[i] - 0.10, y[i] + 0.10],
        color="gray",
        alpha=0.5
    )

ax.set_yticks(y, labels)
ax.invert_yaxis()

ax.set_xlim(0.5, 1.0)
ax.set_xlabel("Spearman correlation")

ax.grid(axis="x", alpha=0.2)
ax.legend(loc="lower right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig.savefig(
    OUT_DIR / "accessibility_adjusted_correlations.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)

for level, df in datasets.items():

    df = df.copy()

    df["accessibility_group"] = pd.qcut(
        df["accessibility"],
        q=5,
        duplicates="drop"
    )

    print(f"\n{level} correlations by accessibility:")

    for group, subset in df.groupby(
        "accessibility_group",
        observed=True
    ):
        corr = subset[COLS].corr(method="spearman")

        print(
            group,
            "Pre vs CNN:",
            round(corr.loc["pre_mean", "scbasset_mean"], 4),
            "Post vs CNN:",
            round(corr.loc["post_mean", "scbasset_mean"], 4)
        )

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4),
    sharey=True
)

for ax, (level, df) in zip(axes, datasets.items()):

    df = df.copy()

    df["accessibility_group"] = pd.qcut(
        df["accessibility"],
        q=5,
        duplicates="drop"
    )

    pre_corr = []
    post_corr = []

    for _, subset in df.groupby(
        "accessibility_group",
        observed=True
    ):
        corr = subset[COLS].corr(method="spearman")

        pre_corr.append(
            corr.loc["pre_mean", "scbasset_mean"]
        )

        post_corr.append(
            corr.loc["post_mean", "scbasset_mean"]
        )

    x = np.arange(1, len(pre_corr) + 1)

    ax.plot(
        x, pre_corr,
        marker="o",
        linewidth=2,
        label="Pre NTv3 vs scBasset"
    )

    ax.plot(
        x, post_corr,
        marker="o",
        linewidth=2,
        label="Post NTv3 vs scBasset"
    )

    ax.set_xticks(x, [f"Q{i}" for i in x])
    ax.set_ylim(0.5, 1.0)

    ax.set_title(f"{level}-level agreement")
    ax.set_xlabel("Accessibility quintile")
    ax.grid(alpha=0.2)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Spearman correlation")

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.02),
    ncol=2,
    frameon=False,
    fontsize=10
)

fig.tight_layout(rect=[0, 0.09, 1, 1])

fig.savefig(
    OUT_DIR / "stratified_correlations.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)
