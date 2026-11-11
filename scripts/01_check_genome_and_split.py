"""Checks not covered by explore_buenrostro.py: split sizes and peaks vs. hg19."""
import anndata
import pysam

AD_FILE = "data/raw/buenrostro/buen_ad_sc.h5ad"
FASTA = "data/genome/hg19.fa"

adata = anndata.read_h5ad(AD_FILE)
chrom = adata.var["chr"].astype(str)
end = adata.var["end"].astype(int)
n = len(chrom)

# How big would each chromosome split be
for c in ["chr16", "chr8", "chr9"]:
    k = (chrom == c).sum()
    print(f"{c}: {k} peaks ({100 * k / n:.1f}%)")

standard = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
print("non-standard peaks (dropped in chrom split):", (~chrom.isin(standard)).sum())

# Compare peaks with the genome
fa = pysam.FastaFile(FASTA)
lengths = dict(zip(fa.references, fa.lengths))
print("chromosomes missing from FASTA:", sorted(set(chrom) - set(lengths)))
past_end = sum(e > lengths[c] for c, e in zip(chrom, end) if c in lengths)
print("peaks past chromosome end:", past_end)