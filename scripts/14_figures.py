"""Make report figures: (1) step-by-step iteration on chr16, (2) UMAPs of cell embeddings."""
import glob
import json
import os
import re

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

AD_FILE = "data/raw/buenrostro/buen_ad_sc.h5ad"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# ---------- Collect per-run validation metrics ----------
rows = []
for d in sorted(glob.glob("results/*")):
    if not os.path.exists(f"{d}/metrics.json"):
        continue
    m = json.load(open(f"{d}/metrics.json"))
    if "val" not in m:
        continue
    row = dict(run=os.path.basename(d), **m["val"])
    if os.path.exists(f"{d}/ari.json"):
        row["ari"] = json.load(open(f"{d}/ari.json"))["ari"]
    rows.append(row)
df = pd.DataFrame(rows)
df["config"] = df["run"].str.replace(r"_seed\d+$", "", regex=True)

floor = df.loc[df.config == "control_random", "per_peak_auroc"].mean()
df["peak_gain"] = df["per_peak_auroc"] - floor
 
steps = [
    ("Random", "control_random"),
    ("v1\nmean", "v1_final_mean"),
    ("v3a\n7 bins", "v3_final_bins7"),
    ("v4\nadapter", "v4_bins7_adapter64"),
    ("v5\npost*", "v5_post_bins7_adapter64"),
]

scb = df[df.config.str.startswith("scbasset")]

# ---------- Figure 1: iteration ----------
metrics = [("per_cell_auroc", "Per-cell AUROC"),
           ("peak_gain", "Per-peak AUROC\nabove random floor"),
           ("ari", "ARI (cell embeddings\nvs. FACS labels)")]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
x = np.arange(len(steps))
for ax, (col, label) in zip(axes, metrics):
    means = [df.loc[df.config == c, col].mean() for _, c in steps]
    stds = [df.loc[df.config == c, col].std() for _, c in steps]
    colors = ["#9AA0A6"] + ["#3B6EA8"] * 3 + ["#C8702A"]
    # Points instead of bars, so a truncated y-axis does not exaggerate differences
    for xi, mu, sd, c in zip(x, means, stds, colors):
        ax.errorbar(xi, mu, yerr=sd, fmt="o", color=c, ms=7, capsize=3, lw=1.5)
    ax.set_xlim(-0.5, len(steps) - 0.5)
    if len(scb) and col in scb:
        ax.axhline(scb[col].mean(), ls="--", color="black", lw=1.2,
                   label=f"scBasset (n={len(scb)})")
    ax.set_xticks(x)
    ax.set_xticklabels([s for s, _ in steps], fontsize=8)
    ax.set_ylabel(label)
    if col == "per_cell_auroc":
        ax.set_ylim(0.45, 0.82)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("NTv3 iterations on the validation chromosome (chr16), mean ± s.d. over 3 seeds", y=1.02)
fig.text(0.5, -0.06, "*Post-trained NTv3 saw bulk ATAC-seq from the same donors during post-training; "
         "treat as an upper bound.", ha="center", fontsize=8)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/fig1_iteration.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------- Figure 2: UMAPs of cell embeddings ----------
labels = anndata.read_h5ad(AD_FILE).obs["label"].astype(str).values
types = sorted(t for t in set(labels) if t != "UNK")
palette = dict(zip(types, plt.get_cmap("tab10").colors))
palette["UNK"] = (0.85, 0.85, 0.85)

panels = [("Random control", "results/final_control_seed0"),
          ("NTv3 pre-trained", "results/final_pre_seed0"),
          ("NTv3 post-trained*", "results/final_post_seed0")]
scb_dirs = [d for d in sorted(glob.glob("results/scbasset_chrom_seed*"))
            if os.path.exists(f"{d}/cell_embeddings.npy")]
if scb_dirs:
    panels.append(("scBasset", scb_dirs[0]))

fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8))
for ax, (title, d) in zip(np.atleast_1d(axes), panels):
    emb = np.load(f"{d}/cell_embeddings.npy")
    a = anndata.AnnData(emb)
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X", random_state=0)
    sc.tl.umap(a, random_state=0)
    u = a.obsm["X_umap"]
    order = np.argsort(labels != "UNK")  # draw UNK first, underneath
    ax.scatter(u[order, 0], u[order, 1], s=3, linewidths=0,
               c=[palette[l] for l in labels[order]])
    ari = json.load(open(f"{d}/ari.json"))["ari"] if os.path.exists(f"{d}/ari.json") else np.nan
    ax.set_title(f"{title}\nARI = {ari:.2f} (seed {d.rsplit('seed', 1)[-1]})", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
handles = [plt.Line2D([], [], marker="o", ls="", color=palette[t], label=t) for t in types + ["UNK"]]
fig.legend(handles=handles, loc="center right", frameon=False, fontsize=8, bbox_to_anchor=(1.07, 0.5))
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/fig2_umap.{ext}", dpi=300, bbox_inches="tight")
print("saved figures to", OUT)