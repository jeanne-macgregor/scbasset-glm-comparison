"""Collect metrics.json and ari.json from every run into one table."""
import glob
import json
import os

import pandas as pd

rows = []
for d in sorted(glob.glob("results/*")):
    m = os.path.join(d, "metrics.json")
    if not os.path.exists(m):
        continue
    r = json.load(open(m))
        # .get() so runs from other scripts (e.g. scBasset) without these fields still load
    row = dict(run=os.path.basename(d), feature=r.get("feature", os.path.basename(d)),
               pool=r.get("pool", "-"), control=r.get("control", "none"),
               seed=r.get("seed"), best_epoch=r.get("best_epoch"), **r.get("val", {}))
    a = os.path.join(d, "ari.json")
    if os.path.exists(a):
        row["ari"] = json.load(open(a))["ari"]
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("results/summary_runs.csv", index=False)
cols = ["per_cell_auroc", "per_peak_auroc", "ari"]
# Group by run name without the seed suffix, so settings like --adapter stay separate
df["config"] = df["run"].str.replace(r"_seed\d+$", "", regex=True)
table = df.groupby(["control", "config"])[cols].agg(["mean", "std"]).round(4)
print(table.to_string())