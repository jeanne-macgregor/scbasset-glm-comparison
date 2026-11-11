import anndata as ad
import numpy as np

path = "data/raw/buenrostro/buen_ad_sc.h5ad"
adata = ad.read_h5ad(path)

# print(adata)
# print("Matrix shape:", adata.shape)

# print("\nCell metadata:")
# print(adata.obs.head())

# print("\nGenomic region metadata:")
# print(adata.var.head())

# print("\nCell types:")
# print(adata.obs["label"].value_counts())

# print("\nAccessibility matrix:")
# print(adata.X[:5, :5])


# print("Chromosomes:")
# print(adata.var["chr"].value_counts())

# print("\nRegion lengths:")
# lengths = adata.var["end"] - adata.var["start"]
# print(lengths.describe())

# print("\nAccessibility values:")
# print(np.unique(adata.X.data))

# print("\nMatrix density:")
# print(adata.X.nnz / (adata.n_obs * adata.n_vars))

# # Number of cells with nonzero accessibility per region
# calculated_n_cells = np.asarray((adata.X > 0).sum(axis=0)).ravel()

# # Compare against the provided metadata
# stored_n_cells = adata.var["n_cells"].to_numpy()

# print("Metadata matches:", np.array_equal(calculated_n_cells, stored_n_cells))
# print("First 10 calculated:", calculated_n_cells[:10])
# print("First 10 metadata:", stored_n_cells[:10])

# print(adata.uns)

threshold = 0.05 * adata.n_obs

keep_peaks = adata.var["n_cells"] >= threshold

print("Total peaks:", adata.n_vars)
print("Peaks retained:", keep_peaks.sum())
print("Peaks removed:", (~keep_peaks).sum())
print("Percentage retained:", 100 * keep_peaks.mean())