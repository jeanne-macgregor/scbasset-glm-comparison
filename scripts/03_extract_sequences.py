"""Extract peak-centered DNA windows for NTv3 (length must be divisible by 128)."""
import argparse

import anndata
import h5py
import numpy as np
import pysam

p = argparse.ArgumentParser()
p.add_argument("--ad_file", default="data/raw/buenrostro/buen_ad_sc.h5ad")
p.add_argument("--fasta", default="data/genome/hg19.fa")
p.add_argument("--seq_len", type=int, default=1536)
p.add_argument("--out", default=None)
args = p.parse_args()
assert args.seq_len % 128 == 0, "NTv3 needs length divisible by 128"
out = args.out or f"data/processed/seqs_{args.seq_len}.h5"

# Byte lookup: A=0, C=1, G=2, T=3, everything else = N (4)
CODE = np.full(256, 4, dtype=np.uint8)
for i, b in enumerate("ACGT"):
    CODE[ord(b)] = i
    CODE[ord(b.lower())] = i


def fetch_window(fa, chrom, start, end, seq_len):
    # Center on the peak midpoint, pad with N past chromosome ends
    mid = (start + end) // 2
    s = mid - seq_len // 2
    e = s + seq_len
    clen = fa.get_reference_length(chrom)
    seq = fa.fetch(chrom, max(0, s), min(e, clen)).upper()
    seq = "N" * max(0, -s) + seq + "N" * max(0, e - clen)
    return CODE[np.frombuffer(seq.encode(), dtype=np.uint8)]


ad = anndata.read_h5ad(args.ad_file)
chrom = ad.var["chr"].astype(str).values
start = ad.var["start"].astype(int).values
end = ad.var["end"].astype(int).values

fa = pysam.FastaFile(args.fasta)
codes = np.zeros((len(chrom), args.seq_len), dtype=np.uint8)
for i in range(len(chrom)):
    codes[i] = fetch_window(fa, chrom[i], start[i], end[i], args.seq_len)
    if i % 20000 == 0:
        print(f"{i}/{len(chrom)}")

acgt = codes < 4
print("N fraction:", 1 - acgt.mean())
print("GC fraction:", np.isin(codes, [1, 2]).sum() / acgt.sum())  # expect ~0.5-0.6

with h5py.File(out, "w") as f:
    f.create_dataset("seq_codes", data=codes, compression="gzip")
    f.create_dataset("chr", data=chrom.astype("S"))
    f.create_dataset("start", data=start)
    f.create_dataset("end", data=end)
    f.attrs["seq_len"] = args.seq_len
    f.attrs["alphabet"] = "ACGTN"
    f.attrs["center_1344_offset"] = (args.seq_len - 1344) // 2
print("saved", out, codes.shape)