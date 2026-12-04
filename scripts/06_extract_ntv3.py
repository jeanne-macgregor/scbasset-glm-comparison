"""Extract frozen NTv3 embeddings for all peaks, averaged over both strands."""
import argparse
import time

import h5py
import jax.numpy as jnp
import numpy as np
from flax import nnx 
from nucleotide_transformer_v3.pretrained import get_pretrained_ntv3_model, get_posttrained_ntv3_model
p = argparse.ArgumentParser()
p.add_argument("--model", default="NTv3_100M_pre")
p.add_argument("--seqs", default="data/processed/seqs_1536.h5")
p.add_argument("--out", default="data/processed/ntv3_100M_pre_1536.h5")
p.add_argument("--n", type=int, default=None)  # limit peaks for a test run
p.add_argument("--batch", type=int, default=50)
p.add_argument("--pool_bp", type=int, default=16)
p.add_argument("--post", action="store_true")  # post-trained model, conditioned on species
p.add_argument("--final_only", action="store_true")  # skip per-layer outputs to save disk
args = p.parse_args()

CENTER = 1344  # scBasset window, kept at the middle of the input
COMP = np.array([3, 2, 1, 0, 4], dtype=np.uint8)  # A<->T, C<->G, N stays N

with h5py.File(args.seqs, "r") as f:
    codes = f["seq_codes"][: args.n] if args.n else f["seq_codes"][:]
N, S = codes.shape
off = (S - CENTER) // 2
n_bins = CENTER // args.pool_bp
print(f"{N} peaks, length {S}, center offset {off}, {n_bins} bins of {args.pool_bp} bp")

# Load once to read the number of layers, then reload saving the layers we need
load = get_posttrained_ntv3_model if args.post else get_pretrained_ntv3_model
_, _, cfg = load(args.model)
L = cfg.num_layers
save_layers = [] if args.final_only else list(range(1, L + 1))
model, tokenizer, cfg = load(args.model, embeddings_layers_to_save=tuple(save_layers))
D = cfg.embed_dim
species = int(model.encode_species("human")[0]) if args.post else None

# Integer code (ACGTN) -> NTv3 token id, checked against the string tokenizer
lut = np.asarray(tokenizer.batch_np_tokenize(["ACGTN"])[0])
test = "".join(np.array(list("ACGTN"))[codes[0]])
assert np.array_equal(lut[codes[0]], tokenizer.batch_np_tokenize([test])[0])


@nnx.jit
def forward(model, tokens):
    # Pool on the GPU so only small arrays come back
    if args.post:
        # Post-trained model needs a species token per sequence
        # numpy, not jnp: the model's Python assert needs concrete values inside jit
        out = model(tokens, np.full((tokens.shape[0],), species, dtype=np.int32))
    else:
        out = model(tokens)
    res = {f"layer_{k}": out[f"embeddings_{k}"] for k in save_layers}
    center = out["embedding"][:, off : off + CENTER]
    b = center.shape[0]
    res["final_bins"] = center.reshape(b, n_bins, args.pool_bp, -1).mean(axis=2)
    res["final_mean"] = center.mean(axis=1)
    return res


f = h5py.File(args.out, "w")
dsets = {f"layer_{k}": f.create_dataset(f"layer_{k}", (N, S // 128, D), dtype="f2")
         for k in save_layers}
dsets["final_bins"] = f.create_dataset("final_bins", (N, n_bins, D), dtype="f2")
dsets["final_mean"] = f.create_dataset("final_mean", (N, D), dtype="f4")
f.attrs.update(model=args.model, seq_len=S, center=CENTER, pool_bp=args.pool_bp,
               num_layers=L, rc_averaged=True)

t0 = time.time()
for i in range(0, N, args.batch):
    x = codes[i : i + args.batch]
    fwd = forward(model, jnp.asarray(lut[x]))
    rev = forward(model, jnp.asarray(lut[COMP[x][:, ::-1]]))  # reverse complement
    for k, d in dsets.items():
        a, r = np.asarray(fwd[k]), np.asarray(rev[k])
        if r.ndim == 3:
            r = r[:, ::-1]  # flip positions back to the forward strand
        d[i : i + len(x)] = ((a + r) / 2).astype(d.dtype)
    if (i // args.batch) % 100 == 0:
        print(f"{i + len(x)}/{N}  {time.time() - t0:.0f} s", flush=True)
f.close()
print(f"done in {(time.time() - t0) / 60:.1f} min -> {args.out}")