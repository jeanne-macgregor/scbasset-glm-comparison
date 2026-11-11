"""Smoke test: load NTv3, check output shapes, and time 1,000 peaks."""
import argparse
import time

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from nucleotide_transformer_v3.pretrained import get_pretrained_ntv3_model

p = argparse.ArgumentParser()
p.add_argument("--model", default="NTv3_100M_pre")
p.add_argument("--seqs", default="data/processed/seqs_1536.h5")
p.add_argument("--n", type=int, default=1000)
p.add_argument("--batch", type=int, default=50)  # n should be divisible by batch
args = p.parse_args()

print("devices:", jax.devices())

# Load once to read the number of transformer layers
_, _, cfg = get_pretrained_ntv3_model(args.model)
L = cfg.num_layers
print(f"embed_dim {cfg.embed_dim}, num_layers {L}, num_downsamples {cfg.num_downsamples}")

# Reload and save every transformer layer (float32: T4 has no fast bf16)
model, tokenizer, cfg = get_pretrained_ntv3_model(
    args.model, embeddings_layers_to_save=tuple(range(1, L + 1)))


@nnx.jit
def forward(model, tokens):
    return model(tokens)


# Decode stored integer codes back to strings
ALPHABET = np.array(list("ACGTN"))
with h5py.File(args.seqs, "r") as f:
    codes = f["seq_codes"][: args.n]
seqs = ["".join(ALPHABET[c]) for c in codes]

# Warm-up call compiles the model; not timed
tok = jnp.asarray(tokenizer.batch_np_tokenize(seqs[: args.batch]))
print("tokens shape:", tok.shape)
out = forward(model, tok)
for k in sorted(out):
    print(f"  {k}: {out[k].shape} {out[k].dtype}")

# Timed run
t0 = time.time()
pooled = []
for i in range(0, args.n, args.batch):
    tok = jnp.asarray(tokenizer.batch_np_tokenize(seqs[i : i + args.batch]))
    out = forward(model, tok)
    pooled.append(np.asarray(out["embedding"].mean(axis=1)))  # forces GPU sync
dt = time.time() - t0

pooled = np.concatenate(pooled)
print(f"\n{args.n} peaks in {dt:.1f} s, pooled shape {pooled.shape}")
est = dt / args.n * 103151
print(f"estimate for all 103,151 peaks: {est / 60:.1f} min "
      f"(x2 with reverse complement: {2 * est / 60:.1f} min)")