# Export the pooled NTv3 features used by the head (final_mean, 7-bin final) as float16
import sys
import h5py

src, dst = sys.argv[1], sys.argv[2]
CHUNK = 5000

with h5py.File(src, "r") as f, h5py.File(dst, "w") as g:
    n, n_bins, d = f["final_bins"].shape  # (N, 84, 768)
    g.create_dataset("final_mean", data=f["final_mean"][:].astype("f2"))
    out = g.create_dataset("final_bins7", (n, 7, d), dtype="f2")
    for i in range(0, n, CHUNK):
        x = f["final_bins"][i:i + CHUNK].astype("f4")
        # Same pooling as 07_train_head.py --pool bins7: 12 consecutive 16 bp bins per group
        out[i:i + CHUNK] = x.reshape(x.shape[0], 7, n_bins // 7, d).mean(axis=2)
    for k, v in f.attrs.items():
        g.attrs[k] = v
    g.attrs["note"] = "Row order = peak order in buenrostro ad.var (103,151 peaks)"
    print(dst, g["final_mean"].shape, g["final_bins7"].shape)