"""scBasset preprocessing with a precomputed split (default: chromosome split)."""
import argparse
import os

import anndata
import h5py
import numpy as np
from scipy import sparse
from scbasset.utils import make_h5_sparse

p = argparse.ArgumentParser()
p.add_argument("--ad_file", default="data/raw/buenrostro/buen_ad_sc.h5ad")
p.add_argument("--input_fasta", default="data/genome/hg19.fa")
p.add_argument("--split_file", default="data/processed/splits_chrom.h5")
p.add_argument("--out_path", default="data/processed/scbasset_chrom")
args = p.parse_args()
os.makedirs(args.out_path, exist_ok=True)

ad = anndata.read_h5ad(args.ad_file)
with h5py.File(args.split_file, "r") as f:
    ids = {k: f[f"{k}_ids"][:] for k in ["train", "val", "test"]}

ad.write(f"{args.out_path}/ad.h5ad")
ad.var.loc[:, ["chr", "start", "end"]].to_csv(
    f"{args.out_path}/peaks.bed", sep="\t", header=False, index=False)

with h5py.File(f"{args.out_path}/splits.h5", "w") as f:
    for k, v in ids.items():
        f.create_dataset(f"{k}_ids", data=v)

# Labels: peaks x cells, same layout as scBasset
m = ad.X.tocoo().transpose().tocsr()
for k, v in ids.items():
    sparse.save_npz(f"{args.out_path}/m_{k}.npz", m[v, :], compressed=False)

# One-hot sequences (1,344 bp) for the CNN
make_h5_sparse(ad, f"{args.out_path}/all_seqs.h5", args.input_fasta)
for k, v in ids.items():
    make_h5_sparse(ad[:, v], f"{args.out_path}/{k}_seqs.h5", args.input_fasta)
print("done:", args.out_path)