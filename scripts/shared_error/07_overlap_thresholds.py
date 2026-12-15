"""Calculate analytical accessibility-matched overlap across hardest-set thresholds."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

OUT_DIR = Path(os.environ.get("ANALYSIS_DIR", "results/error_analysis_test"))

MODELS = ["pre", "post", "scbasset"]

THRESHOLDS = [0.05, 0.10, 0.15, 0.20]

results = []

for level in ["peak", "cell"]:

    df = pd.read_csv(
        OUT_DIR / f"per_{level}_metrics.csv"
    )

    df = df.dropna(
        subset=[f"{m}_mean" for m in MODELS]
    ).reset_index(drop=True)

    n = len(df)

    df["group"] = pd.qcut(
        df["accessibility"],
        q=5,
        duplicates="drop"
    )

    groups = [
        set(subset.index)
        for _, subset in df.groupby(
            "group", observed=True
        )
    ]

    for threshold in THRESHOLDS:

        k = int(threshold * n)

        hard = {
            m: set(df.nsmallest(k, f"{m}_mean").index)
            for m in MODELS
        }

        comparisons = [
            ("pre", "scbasset"),
            ("post", "scbasset"),
            ("pre", "post", "scbasset")
        ]

        for comp in comparisons:

            observed = len(
                set.intersection(*(hard[m] for m in comp))
            ) / k

            random_expected = (k / n)**(len(comp) - 1)

            matched_expected = sum(
                len(group) * np.prod([
                    len(hard[m] & group) / len(group)
                    for m in comp
                ])
                for group in groups
            ) / k

            results.append({
                "level": level,
                "threshold": threshold,
                "comparison": " vs ".join(comp),
                "observed_pct": 100 * observed,
                "random_pct": 100 * random_expected,
                "matched_pct": 100 * matched_expected,
                "enrichment": observed / matched_expected
            })

summary = pd.DataFrame(results)

print(summary.round(3).to_string(index=False))

summary.to_csv(
    OUT_DIR / "overlap_thresholds.csv",
    index=False
)

df = summary.copy()

comparisons = [
    "pre vs scbasset",
    "post vs scbasset",
    "pre vs post vs scbasset"
]

labels = ["Pre/CNN", "Post/CNN", "All three"]

fig, axes = plt.subplots(
    1, 2,
    figsize=(8, 3),
    sharey=True
)

x = np.arange(3)
width = 0.34

for ax, level in zip(axes, ["peak", "cell"]):

    subset = df[
        (df["level"] == level)
        & np.isclose(df["threshold"], 0.10)
    ].set_index("comparison").loc[comparisons]

    observed = ax.bar(
        x - width/2,
        subset["observed_pct"],
        width,
        color="#5489bc",
        label="Observed"
    )

    expected = ax.bar(
        x + width/2,
        subset["matched_pct"],
        width,
        color="#AAAAAA",
        label="Accessibility-matched"
    )

    ax.bar_label(
        observed,
        fmt="%.1f",
        padding=2,
        fontsize=9
    )

    ax.bar_label(
        expected,
        fmt="%.1f",
        padding=2,
        fontsize=8
    )

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.set_title(f"{level.capitalize()} level")

    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Hardest-10% overlap (%)")

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.02),
    ncol=2,
    frameon=False,
    fontsize=9
)

fig.tight_layout(rect=[0, 0.10, 1, 1])

fig.savefig(
    OUT_DIR / "hardest_overlap.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)
