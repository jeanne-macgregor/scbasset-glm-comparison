"""Estimate accessibility-matched hardest-decile overlap using 1,000 random draws."""

import os
import numpy as np
import pandas as pd

from pathlib import Path
from itertools import combinations

OUT_DIR = Path(os.environ.get("ANALYSIS_DIR", "results/error_analysis_test"))

MODELS = ["pre", "post", "scbasset"]
N_PERM = 1000

rng = np.random.default_rng(42)

comparisons = list(combinations(MODELS, 2))
comparisons.append(tuple(MODELS))

results = []

for level in ["peak", "cell"]:

    df = pd.read_csv(
        OUT_DIR / f"per_{level}_metrics.csv"
    )

    df = df.dropna(
        subset=[f"{m}_mean" for m in MODELS]
    ).reset_index(drop=True)

    n = len(df)
    k = int(0.10 * n)

    # Actual hardest observations
    hard = {
        m: set(df.nsmallest(k, f"{m}_mean").index)
        for m in MODELS
    }

    # Accessibility quintiles
    df["group"] = pd.qcut(
        df["accessibility"],
        q=5,
        duplicates="drop"
    )

    groups = [
        subset.index.to_numpy()
        for _, subset in df.groupby(
            "group", observed=True
        )
    ]

    # Number of hardest observations in each group
    counts = {
        m: [
            len(hard[m].intersection(group))
            for group in groups
        ]
        for m in MODELS
    }

    simulated = {
        comp: [] for comp in comparisons
    }

    # Accessibility-matched random sampling
    for _ in range(N_PERM):

        shuffled = {}

        for m in MODELS:

            shuffled[m] = set()

            for group, count in zip(groups, counts[m]):

                selected = rng.choice(
                    group,
                    size=count,
                    replace=False
                )

                shuffled[m].update(selected)

        for comp in comparisons:

            shared = set.intersection(
                *(shuffled[m] for m in comp)
            )

            simulated[comp].append(len(shared) / k)

    # Compare observed and expected overlaps
    for comp in comparisons:

        observed = len(
            set.intersection(*(hard[m] for m in comp))
        ) / k

        random_expected = (k / n)**(len(comp) - 1)

        null = np.array(simulated[comp])

        results.append({
            "level": level,
            "comparison": " vs ".join(comp),
            "observed_pct": 100 * observed,
            "random_expected_pct": 100 * random_expected,
            "matched_expected_pct": 100 * null.mean(),
            "matched_lower_pct": 100 * np.quantile(null, 0.025),
            "matched_upper_pct": 100 * np.quantile(null, 0.975),
            "enrichment": observed / null.mean()
        })

summary = pd.DataFrame(results)

print(summary.round(3).to_string(index=False))

summary.to_csv(
    OUT_DIR / "overlap_baselines.csv",
    index=False
)
