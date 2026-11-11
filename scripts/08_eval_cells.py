"""Cluster learned cell embeddings and compare with FACS labels (ARI)."""
import argparse
import json

import anndata
import numpy as np
import scanpy as sc
from sklearn.metrics import adjusted_rand_score

p = argparse.ArgumentParser()
p.add_argument("--run_dir", required=True)
p.add_argument("--ad_file", default="data/raw/buenrostro/buen_ad_sc.h5ad")
p.add_argument("--n_neighbors", type=int, default=15)
args = p.parse_args()

labels = anndata.read_h5ad(args.ad_file).obs["label"].astype(str).values
emb = np.load(f"{args.run_dir}/cell_embeddings.npy")  # (n_cells, 32): final-layer weights
keep = labels != "UNK"  # unlabeled cells are not scored
a = anndata.AnnData(emb[keep])
a.obs["label"] = labels[keep]
n_types = a.obs["label"].nunique()

sc.pp.neighbors(a, n_neighbors=args.n_neighbors, use_rep="X")

# Binary search for the Leiden resolution that gives one cluster per cell type
lo, hi = 0.01, 5.0
for _ in range(30):
    res = (lo + hi) / 2
    sc.tl.leiden(a, resolution=res, random_state=0)
    k = a.obs["leiden"].nunique()
    if k == n_types:
        break
    lo, hi = (res, hi) if k < n_types else (lo, res)

ari = adjusted_rand_score(a.obs["label"], a.obs["leiden"])
print(f"cell types {n_types}, clusters {k}, resolution {res:.3f}, ARI {ari:.3f}")
json.dump(dict(ari=ari, n_types=int(n_types), n_clusters=int(k), resolution=res),
          open(f"{args.run_dir}/ari.json", "w"), indent=2)