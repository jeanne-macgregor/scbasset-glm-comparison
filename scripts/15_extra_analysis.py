"""Extra analyses on the test set: depth floor, bootstrap CIs, and breakdowns."""
import glob
import json
import os

import anndata
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

AD_FILE = "data/raw/buenrostro/buen_ad_sc.h5ad"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(0)

MODELS = {"Random": "results/final_control_seed*",
          "Pre-trained": "results/final_pre_seed*",
          "Post-trained*": "results/final_post_seed*",
          "scBasset": "results/scbasset_chrom_seed*"}
COLORS = {"Random": "#9AA0A6", "Pre-trained": "#3B6EA8", "Post-trained*": "#C8702A", "scBasset": "#172033"}


def auroc_rows(y, s):
    # AUROC of each row via ranks (ties averaged); NaN when a row has one class only
    r = rankdata(s, axis=1)
    n1 = y.sum(1)
    n0 = y.shape[1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        a = ((r * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a[(n1 == 0) | (n0 == 0)] = np.nan
    return a


ad = anndata.read_h5ad(AD_FILE)
labels = ad.obs["label"].astype(str).values
X = (ad.X.T.tocsr() > 0)  # peaks x cells
depth = np.asarray(X.sum(0)).ravel()  # open peaks per cell, a proxy for sequencing depth

# Per-model, seed-averaged per-cell and per-peak AUROC on the test peaks
te, Y = None, None
pc, pp, bias = {}, {}, {}
for name, pattern in MODELS.items():
    dirs = [d for d in sorted(glob.glob(pattern)) if os.path.exists(f"{d}/test_pred.npy")]
    if not dirs:
        print(f"skip {name}: no test_pred.npy")
        continue
    ids = np.load(f"{dirs[0]}/test_ids.npy")
    if te is None:
        te = ids
        Y = X[te].toarray().astype(np.float32)
    assert np.array_equal(ids, te), f"{name} uses different test peaks"
    cell_runs, peak_runs = [], []
    for d in dirs:
        P = np.load(f"{d}/test_pred.npy").astype(np.float32)
        cell_runs.append(auroc_rows(Y.T, P.T))
        peak_runs.append(auroc_rows(Y, P))
    pc[name] = np.nanmean(cell_runs, axis=0)
    pp[name] = np.nanmean(peak_runs, axis=0)
    if os.path.exists(f"{dirs[0]}/model.pt"):
        bias[name] = torch.load(f"{dirs[0]}/model.pt", map_location="cpu")["final.bias"].numpy()
    print(f"{name:14s} seeds {len(dirs)}  per-cell {np.nanmean(pc[name]):.4f}  per-peak {np.nanmean(pp[name]):.4f}")

stats = {}

# ---------- A: the per-peak floor is sequencing depth ----------
depth_only = np.nanmean(auroc_rows(Y, np.tile(depth, (len(Y), 1))))
rho = spearmanr(bias["Random"], depth).correlation
stats["depth_only_per_peak_auroc"] = float(depth_only)
stats["random_bias_vs_depth_spearman"] = float(rho)
print(f"\nA. depth-only per-peak AUROC (no training): {depth_only:.4f}")
print(f"   random-control per-peak AUROC:             {np.nanmean(pp['Random']):.4f}")
print(f"   Spearman(random-control cell bias, depth): {rho:.3f}")

fig, ax = plt.subplots(figsize=(4.8, 3.8))
ax.scatter(np.log10(depth), bias["Random"], s=4, color="#3B6EA8", alpha=0.6, linewidths=0)
ax.set_xlabel("log10 open peaks per cell (sequencing depth)")
ax.set_ylabel("Learned per-cell bias\n(random-embedding control)")
ax.set_title(f"Spearman ρ = {rho:.2f}; depth-only per-peak AUROC = {depth_only:.3f}", fontsize=9)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/fig3_depth_floor.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------- B: bootstrap 95% CIs for model differences ----------
def boot_ci(diff, n=2000):
    diff = diff[~np.isnan(diff)]
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

pairs = [("Post-trained*", "Pre-trained"), ("Pre-trained", "Random")]
if "scBasset" in pc:
    pairs += [("Post-trained*", "scBasset"), ("scBasset", "Pre-trained")]
print("\nB. bootstrap 95% CI of mean difference (cells for per-cell, peaks for per-peak)")
for a, b in pairs:
    for metric, d in [("per-cell", pc), ("per-peak", pp)]:
        m, lo, hi = boot_ci(d[a] - d[b])
        stats[f"{a} - {b} {metric}"] = [m, lo, hi]
        print(f"   {a:14s} - {b:12s} {metric}: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

# ---------- C + D: breakdowns ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

# C: per-peak gain above the random floor, by how many cells open the peak
frac = Y.mean(1)
edges = np.quantile(frac, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
bins = np.clip(np.digitize(frac, edges[1:-1]), 0, 4) 
names = [f"{100 * edges[i]:.1f}–{100 * edges[i + 1]:.1f}%" for i in range(5)]
ax = axes[0]
for name in pp:
    if name == "Random":
        continue
    gain = [np.nanmean(pp[name][bins == k]) - np.nanmean(pp["Random"][bins == k]) for k in range(5)]
    ax.plot(range(5), gain, "o-", color=COLORS[name], label=name)
ax.axhline(0, color="#9AA0A6", lw=1)
ax.set_xticks(range(5))
ax.set_xticklabels(names, fontsize=8)
ax.set_xlabel("Fraction of cells where the peak is open (quintiles)")
ax.set_ylabel("Per-peak AUROC above random floor")
ax.legend(frameon=False, fontsize=8)
stats["peak_frequency_bins"] = names

# D: per-cell AUROC by FACS cell type
types = [t for t in sorted(set(labels)) if t != "UNK"] + ["UNK"]
ax = axes[1]
width = 0.8 / len(pc)
for i, name in enumerate(pc):
    means = [np.nanmean(pc[name][labels == t]) for t in types]
    sems = [np.nanstd(pc[name][labels == t]) / np.sqrt((labels == t).sum()) for t in types]
    ax.errorbar(np.arange(len(types)) + (i - (len(pc) - 1) / 2) * width, means, yerr=sems,
                fmt="o", ms=4, color=COLORS[name], label=name, capsize=2)
ax.set_xticks(range(len(types)))
ax.set_xticklabels([f"{t}\n(n={(labels == t).sum()})" for t in types], fontsize=7)
ax.set_ylabel("Per-cell AUROC (test)") 
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/fig4_breakdowns.{ext}", dpi=300, bbox_inches="tight")

json.dump(stats, open("results/extra_stats.json", "w"), indent=2)
print("\nsaved figures/fig3_depth_floor.*, figures/fig4_breakdowns.*, results/extra_stats.json")