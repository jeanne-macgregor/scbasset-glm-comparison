"""Compare post- vs pre-trained NTv3 gains on PBMC (other donors) and on Buenrostro
restricted to peaks open in >=5% of cells, the same filter PBMC used."""
import glob
import json

import anndata
import numpy as np
from scipy.stats import rankdata


def auroc_rows(y, s):
    # AUROC of each row via ranks; NaN when a row has one class only
    r = rankdata(s, axis=1)
    n1 = y.sum(1)
    n0 = y.shape[1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        a = ((r * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a[(n1 == 0) | (n0 == 0)] = np.nan
    return a


def from_metrics(prefix, split):
    runs = [json.load(open(f))[split] for f in sorted(glob.glob(f"results/{prefix}_seed*/metrics.json"))]
    pc = np.array([r["per_cell_auroc"] for r in runs])
    pp = np.array([r["per_peak_auroc"] for r in runs])
    return pc, pp


# ---------- PBMC (donors not in NTv3 post-training) ----------
print("PBMC, chromosome split, mean ± s.d. over seeds")
for split in ["val", "test"]:
    floor = from_metrics("pbmc_control", split)[1].mean()
    print(f"  {split}: random per-peak floor {floor:.4f}")
    for name, prefix in [("random", "pbmc_control"), ("pre", "pbmc_pre"), ("post", "pbmc_post")]:
        pc, pp = from_metrics(prefix, split)
        print(f"    {name:6s} n={len(pc)}  per-cell {pc.mean():.4f} ± {pc.std(ddof=1):.4f}  "
              f"per-peak {pp.mean():.4f}  gain {pp.mean() - floor:+.4f}")

# ---------- Buenrostro, test peaks open in >=5% of cells ----------
ad = anndata.read_h5ad("data/raw/buenrostro/buen_ad_sc.h5ad")
X = (ad.X.T.tocsr() > 0)
te = np.load("results/final_pre_seed0/test_ids.npy")
Y = X[te].toarray().astype(np.float32)
keep = Y.mean(1) >= 0.05
print(f"\nBuenrostro test, peaks open in >=5% of cells: {keep.sum()} of {len(keep)}")
pp = {}
for name, pattern in [("random", "final_control"), ("pre", "final_pre"), ("post", "final_post"),
                      ("scBasset", "scbasset_chrom")]:
    runs = [d for d in sorted(glob.glob(f"results/{pattern}_seed*")) if glob.glob(f"{d}/test_pred.npy")]
    vals = [np.nanmean(auroc_rows(Y[keep], np.load(f"{d}/test_pred.npy")[keep].astype(np.float32)))
            for d in runs]
    pp[name] = np.mean(vals)
for name in ["pre", "post", "scBasset"]:
    print(f"    {name:8s} per-peak {pp[name]:.4f}  gain {pp[name] - pp['random']:+.4f}")