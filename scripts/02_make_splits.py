"""Make the random split (scBasset default) and the chromosome split."""
import h5py
import numpy as np
import anndata

AD_FILE = "data/raw/buenrostro/buen_ad_sc.h5ad"
VAL_CHROMS = ["chr16"]
TEST_CHROMS = ["chr8", "chr9"]
STANDARD = [f"chr{i}" for i in range(1, 23)] + ["chrX"]


def random_split(n, seed=10, train_ratio=0.9):
    # Same logic as scbasset.utils.split_train_test_val
    ids = np.arange(n)
    np.random.seed(seed)
    test_val = np.random.choice(ids, int(n * (1 - train_ratio)), replace=False)
    train = np.setdiff1d(ids, test_val)
    val = np.random.choice(test_val, int(len(test_val) / 2), replace=False)
    test = np.setdiff1d(test_val, val)
    return train, test, val


def chrom_split(chrom):
    chrom = np.asarray(chrom)
    keep = np.isin(chrom, STANDARD)  # drops chrY, chrM, contigs
    val = np.where(keep & np.isin(chrom, VAL_CHROMS))[0]
    test = np.where(keep & np.isin(chrom, TEST_CHROMS))[0]
    train = np.where(keep & ~np.isin(chrom, VAL_CHROMS + TEST_CHROMS))[0]
    return train, test, val


def save(path, train, test, val):
    with h5py.File(path, "w") as f:
        f.create_dataset("train_ids", data=train)
        f.create_dataset("test_ids", data=test)
        f.create_dataset("val_ids", data=val)
    print(f"{path}: train {len(train)}, val {len(val)}, test {len(test)}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ad_file", default=AD_FILE)
    p.add_argument("--prefix", default="data/processed/splits")  # writes <prefix>_random.h5, <prefix>_chrom.h5
    args = p.parse_args()
    ad = anndata.read_h5ad(args.ad_file)
    save(f"{args.prefix}_random.h5", *random_split(ad.shape[1]))
    save(f"{args.prefix}_chrom.h5", *chrom_split(ad.var["chr"].astype(str)))