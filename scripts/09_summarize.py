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
    row = dict(run=os.path.basename(d), feature=r["feature"], pool=r["pool"],
               control=r["control"], seed=r["seed"], best_epoch=r["best_epoch"], **r["val"])
    a = os.path.join(d, "ari.json")
    if os.path.exists(a):
        row["ari"] = json.load(open(a))["ari"]
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("results/summary_runs.csv", index=False)
cols = ["per_cell_auroc", "per_peak_auroc", "ari"]
table = df.groupby(["control", "feature", "pool"])[cols].agg(["mean", "std"]).round(4)
print(table.to_string())