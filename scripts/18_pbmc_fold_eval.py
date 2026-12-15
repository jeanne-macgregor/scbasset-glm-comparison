#!/usr/bin/env python
"""Joint region-and-donor control: score PBMC test peaks by Borzoi fold.

PBMC donors lie outside the set identified in NTv3's post-training data, so
splitting PBMC test peaks into Borzoi-trained and Borzoi-held-out regions gives
the first evaluation where neither the donor nor the region was seen during
post-training. PBMC is already on hg38, so unlike 13_fold_eval.py this script
needs no liftover.

Group definition and the fold3/fold4 held-out convention follow 13_fold_eval.py.

    python scripts/18_pbmc_fold_eval.py --runs results/pbmc_*_seed* --dry-run
    python scripts/18_pbmc_fold_eval.py --runs results/pbmc_*_seed* \
        --out results/pbmc_fold_eval.csv
"""

import argparse
import csv
import glob
import gzip
import os
import re
from collections import defaultdict

import anndata
import numpy as np
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)  # run dirs with test_pred.npy
p.add_argument("--ad_file", default="data/raw/pbmc/pbmc_ad.h5ad")
p.add_argument("--folds_bed", default="data/raw/sequences_human.bed.gz")
p.add_argument("--heldout_folds", default="fold3,fold4")
p.add_argument("--out", default=None)
p.add_argument("--dry-run", action="store_true", dest="dry_run")
args = p.parse_args()

HELDOUT = set(x.strip() for x in args.heldout_folds.split(",") if x.strip())
GROUPS = ["ntv3_trained", "ntv3_unseen"]

ad = anndata.read_h5ad(args.ad_file)
chrom = ad.var["chr"].astype(str).values
mid = ((ad.var["start"].astype(int) + ad.var["end"].astype(int)) // 2).values
Y_all = (ad.X.T.tocsr() > 0) if hasattr(ad.X, "tocsr") else (np.asarray(ad.X).T > 0)

# Borzoi fold intervals, hg38. PBMC peaks are hg38 already, so no liftover.
folds = {}
with gzip.open(args.folds_bed, "rt") as f:
    for line in f:
        c, s, e, fold = line.split()[:4]
        folds.setdefault(c, []).append((int(s), int(e), fold))


def ntv3_group(i):
    """Borzoi fold group of peak i, by its center on hg38."""
    pos = int(mid[i])
    for s, e, fold in folds.get(chrom[i], []):
        if s <= pos < e:
            return "ntv3_unseen" if fold in HELDOUT else "ntv3_trained"
    return "not_in_folds"


def scores(y, pred):
    """Mean per-cell and per-peak AUROC, skipping degenerate cells and peaks."""
    cells = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    peaks = [i for i in range(len(y)) if 0 < y[i].sum() < y.shape[1]]
    pc = np.mean([roc_auc_score(y[:, j], pred[:, j]) for j in cells])
    pp = np.mean([roc_auc_score(y[i], pred[i]) for i in peaks])
    return pc, pp


runs = sorted(r.rstrip("/") for r in args.runs
              if os.path.isfile(os.path.join(r, "test_pred.npy")))
if not runs:
    raise SystemExit("No run directory with test_pred.npy among: %s" % args.runs)

te = np.load(os.path.join(runs[0], "test_ids.npy"))
groups = np.array([ntv3_group(i) for i in te])
counts = dict(zip(*np.unique(groups, return_counts=True)))

print("PBMC peaks total      : %d" % ad.n_vars)
print("Test peaks in run 0   : %d  (%s)" % (len(te), runs[0]))
print("Held out for NTv3     : %s" % ", ".join(sorted(HELDOUT)))
print("Peaks per group       : %s" % counts)
print("Runs found            : %s" % ", ".join(os.path.basename(r) for r in runs))

if args.dry_run:
    print("\nDry run. Compare the group counts with 13_fold_eval.py's Buenrostro "
          "split, then rerun without --dry-run.")
    raise SystemExit(0)

rows = []
print("\n%-24s %-13s %6s %9s %9s" % ("run", "group", "n", "per_cell", "per_peak"))
for run in runs:
    te_r = np.load(os.path.join(run, "test_ids.npy"))
    if not np.array_equal(te_r, te):
        raise SystemExit("%s uses a different test split than %s" % (run, runs[0]))
    pred = np.load(os.path.join(run, "test_pred.npy")).astype(np.float32)
    y_all = Y_all[te_r].toarray() if hasattr(Y_all[te_r], "toarray") else Y_all[te_r]
    if pred.shape != y_all.shape:
        pred = pred.T
    for g in GROUPS:
        m = groups == g
        if m.sum() == 0:
            continue
        pc, pp = scores(y_all[m], pred[m])
        rows.append(dict(run=os.path.basename(run), group=g, n=int(m.sum()),
                         per_cell=pc, per_peak=pp))
        print("%-24s %-13s %6d %9.4f %9.4f"
              % (os.path.basename(run), g, m.sum(), pc, pp))

# Average across seeds within each model, then take the gain above the control
# floor computed on the same group of peaks.
def model_of(name):
    return re.sub(r"_seed\d+$", "", name)

agg = defaultdict(list)
for r in rows:
    agg[(model_of(r["run"]), r["group"])].append(r)

floor = {g: np.mean([r["per_peak"] for r in v])
         for (m, g), v in agg.items() if "control" in m}

summary = []
for (model, g), v in sorted(agg.items()):
    pc = float(np.mean([r["per_cell"] for r in v]))
    pp = float(np.mean([r["per_peak"] for r in v]))
    summary.append(dict(model=model, group=g, n_peaks=v[0]["n"], n_seeds=len(v),
                        per_cell=pc, per_cell_sd=float(np.std([r["per_cell"] for r in v])),
                        per_peak=pp, per_peak_sd=float(np.std([r["per_peak"] for r in v])),
                        gain_above_floor=pp - floor.get(g, np.nan)))

print("\n%-20s %-13s %6s %6s %9s %9s %10s"
      % ("model", "group", "n", "seeds", "per_cell", "per_peak", "gain"))
for s in summary:
    print("%-20s %-13s %6d %6d %9.4f %9.4f %10.4f"
          % (s["model"], s["group"], s["n_peaks"], s["n_seeds"],
             s["per_cell"], s["per_peak"], s["gain_above_floor"]))

if args.out:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("\nwrote %s" % args.out)