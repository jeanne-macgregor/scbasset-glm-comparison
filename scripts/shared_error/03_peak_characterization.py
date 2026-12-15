"""Characterize prediction difficulty and accessibility across peaks."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path

OUT_DIR = Path(os.environ.get("ANALYSIS_DIR", "results/error_analysis_test"))
MODELS = ["pre", "post", "scbasset"]

df = pd.read_csv(
    OUT_DIR / "per_peak_metrics.csv"
)

df = df.dropna(subset=[f"{m}_mean" for m in MODELS]).copy()
print(f"Valid peaks: {len(df)}")

# Recover the hardest peak sets
k = int(0.10 * len(df))

hard = {
    model: set(
        df.nsmallest(k, f"{model}_mean")["peak_index"]
    )
    for model in MODELS
}

shared_all = set.intersection(*hard.values())

print(f"Shared hardest peaks: {len(shared_all)}")

print("\nAccessibility vs model performance")

for model in MODELS:
    rho, p = spearmanr(
        df["accessibility"],
        df[f"{model}_mean"]
    )

    print(f"{model}: rho = {rho:.4f}")

df["accessibility_group"] = pd.qcut(
    df["accessibility"],
    q=5,
    duplicates="drop"
)

accessibility_summary = df.groupby(
    "accessibility_group",
    observed=True
).agg(
    n_peaks=("peak_index", "count"),
    mean_accessibility=("accessibility", "mean"),
    scbasset_auroc=("scbasset_mean", "mean"),
    pre_auroc=("pre_mean", "mean"),
    post_auroc=("post_mean", "mean")
)

print("\nPerformance by accessibility group:")
print(accessibility_summary.to_string())

accessibility_summary["pre_gain"] = (
    accessibility_summary["pre_auroc"]
    - accessibility_summary["scbasset_auroc"]
)

accessibility_summary["post_gain"] = (
    accessibility_summary["post_auroc"]
    - accessibility_summary["scbasset_auroc"]
)

print("\nFoundation model gains by accessibility:")
print(accessibility_summary.to_string())

df["shared_hard"] = df["peak_index"].isin(shared_all)

print("\nAccessibility of shared hardest peaks:")

print(
    df.groupby("shared_hard")["accessibility"]
    .describe()
    .to_string()
)

x = np.arange(len(accessibility_summary))

plt.figure(figsize=(8, 5))

for model in MODELS:
    plt.plot(
        x,
        accessibility_summary[f"{model}_auroc"],
        marker="o",
        label=model
    )

plt.xticks(
    x,
    [
        f"{100 * a:.1f}%"
        for a in accessibility_summary["mean_accessibility"]
    ]
)

plt.xlabel("Mean peak accessibility frequency")
plt.ylabel("Mean per-peak AUROC")
plt.title("Prediction performance by peak accessibility")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUT_DIR / "accessibility_performance.png",
    dpi=300
)

plt.close()

cols = [
    "scbasset_mean",
    "pre_mean",
    "post_mean",
    "accessibility"
]

corr = df[cols].corr(method="spearman")

print("\nPartial Spearman correlations")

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

print("\nAUROC variability by accessibility group:")

print(
    df.groupby("accessibility_group", observed=True)[
        ["scbasset_mean", "pre_mean", "post_mean"]
    ].std()
)

print("\nShared hardest peaks by accessibility group:")

print(
    df.groupby("accessibility_group", observed=True)
    .agg(
        n_peaks=("peak_index", "count"),
        n_shared_hard=("shared_hard", "sum"),
        fraction_shared_hard=("shared_hard", "mean")
    )
)

# Additional peak-level summaries and figures (from the original exploratory analysis).
# Correlation between per-peak performances
rho, pvalue = spearmanr(
    df["pre_mean"],
    df["post_mean"]
)

print("\nShared error analysis")
print(f"Spearman correlation: {rho:.4f}")
print(f"P-value: {pvalue:.3e}")

# Fraction of peaks improved by post-training
improved = (df["delta_auroc"] > 0).mean()
worsened = (df["delta_auroc"] < 0).mean()

print(f"Improved peaks: {100 * improved:.2f}%")
print(f"Worsened peaks: {100 * worsened:.2f}%")

# Select the hardest 10% of peaks
k = int(0.10 * len(df))

hard_pre = set(
    df.nsmallest(k, "pre_mean")["peak_index"]
)

hard_post = set(
    df.nsmallest(k, "post_mean")["peak_index"]
)

shared = hard_pre & hard_post
union = hard_pre | hard_post

overlap = len(shared) / k
jaccard = len(shared) / len(union)

expected_random = k**2 / len(df)

print("\nHardest peaks analysis")
print(f"Hardest peaks per model: {k}")
print(f"Shared hardest peaks: {len(shared)}")
print(f"Overlap: {100 * overlap:.2f}%")
print(f"Jaccard index: {jaccard:.4f}")
print(f"Expected random overlap: {expected_random:.1f}")
print(f"Overlap enrichment: {len(shared) / expected_random:.2f}x")

out_dir = OUT_DIR

# Figure 1: Per-peak performance correlation
fig, ax = plt.subplots(figsize=(7, 7))

ax.scatter(
    df["pre_mean"],
    df["post_mean"],
    s=8,
    alpha=0.3
)

ax.plot(
    [0.35, 1], [0.35, 1],
    "--", color="gray",
    label="Equal performance"
)

ax.set_xlim(0.35, 1)
ax.set_ylim(0.35, 1)
ax.set_aspect("equal")

ax.set_xlabel("Pre-trained NTv3 AUROC")
ax.set_ylabel("Post-trained NTv3 AUROC")
ax.set_title(f"Per-peak performance (Spearman ρ = {rho:.3f})")
ax.legend()

fig.tight_layout()
fig.savefig(out_dir / "peak_correlation.png", dpi=300)
plt.close(fig)


# Figure 2: Distribution of improvement
fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(df["delta_auroc"], bins=60, alpha=0.8)

ax.axvline(0, color="black", linestyle="--",
           label="No improvement")

ax.axvline(df["delta_auroc"].mean(),
           color="red", linestyle="--",
           label="Mean improvement")

ax.set_xlabel("Post-trained AUROC − Pre-trained AUROC")
ax.set_ylabel("Number of peaks")
ax.set_title("Effect of post-training on individual peaks")
ax.legend()

fig.tight_layout()
fig.savefig(out_dir / "delta_auroc.png", dpi=300)
plt.close(fig)

mean_cols = ["scbasset_mean", "pre_mean", "post_mean"]

corr = df[mean_cols].corr(method="spearman")

print("\nSpearman correlation matrix:")
print(corr.round(4))

k = int(0.10 * len(df))

hard = {}

for model in MODELS:
    hard[model] = set(
        df.nsmallest(k, f"{model}_mean")["peak_index"]
    )

overlap_matrix = pd.DataFrame(
    index=MODELS,
    columns=MODELS,
    dtype=float
)

for m1 in MODELS:
    for m2 in MODELS:
        overlap_matrix.loc[m1, m2] = (
            len(hard[m1] & hard[m2]) / k
        )

print("\nHardest peaks overlap (%):")
print((100 * overlap_matrix).round(2))

shared_all = (
    hard["scbasset"] &
    hard["pre"] &
    hard["post"]
)

print(f"\nHardest peaks per model: {k}")
print(f"Shared across all three models: {len(shared_all)}")
print(f"Three-way overlap: {100 * len(shared_all) / k:.2f}%")

hard_cnn = df[
    df["peak_index"].isin(hard["scbasset"])
]

print("\nPerformance on scBasset's hardest peaks:")

for model in MODELS:
    print(
        f"{model}: "
        f"{hard_cnn[f'{model}_mean'].mean():.4f}"
    )

for model in ["pre", "post"]:
    delta = (
        hard_cnn[f"{model}_mean"] -
        hard_cnn["scbasset_mean"]
    )

    print(f"\n{model} vs scBasset:")
    print(f"Mean AUROC gain: {delta.mean():.4f}")
    print(f"Median AUROC gain: {delta.median():.4f}")
    print(f"Fraction improved: {(delta > 0).mean():.2%}")

accessibility_summary.to_csv(OUT_DIR / "peak_accessibility_summary.csv")
