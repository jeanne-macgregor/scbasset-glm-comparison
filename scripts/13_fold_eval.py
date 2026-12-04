"""Score test peaks separately by whether NTv3 post-training saw their region (Borzoi folds)."""
import argparse
import gzip

import anndata
import numpy as np
from pyliftover import LiftOver
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)  # run dirs with test_pred.npy
p.add_argument("--ad_file", default="data/raw/buenrostro/buen_ad_sc.h5ad")
p.add_argument("--folds_bed", default="data/raw/sequences_human.bed.gz")
p.add_argument("--chain", default="data/genome/hg19ToHg38.over.chain.gz")
args = p.parse_args()

ad = anndata.read_h5ad(args.ad_file)
chrom = ad.var["chr"].astype(str).values
mid = ((ad.var["start"].astype(int) + ad.var["end"].astype(int)) // 2).values
Y_all = (ad.X.T.tocsr() > 0)

# Borzoi fold intervals (hg38); NTv3 used fold3 = test, fold4 = val, others = train
folds = {}
with gzip.open(args.folds_bed, "rt") as f:
    for line in f:
        c, s, e, fold = line.split()[:4]
        folds.setdefault(c, []).append((int(s), int(e), fold))
lo = LiftOver(args.chain)


def ntv3_group(i):
    # Lift the peak center hg19 -> hg38, then find its Borzoi fold
    hit = lo.convert_coordinate(chrom[i], int(mid[i]))
    if not hit:
        return "unmapped"
    c, pos = hit[0][0], hit[0][1]
    for s, e, fold in folds.get(c, []):
        if s <= pos < e:
            return "ntv3_unseen" if fold in ("fold3", "fold4") else "ntv3_trained"
    return "not_in_folds"


def scores(y, pred):
    cells = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    peaks = [i for i in range(len(y)) if 0 < y[i].sum() < y.shape[1]]
    pc = np.mean([roc_auc_score(y[:, j], pred[:, j]) for j in cells])
    pp = np.mean([roc_auc_score(y[i], pred[i]) for i in peaks])
    return pc, pp


groups = None
print(f"{'run':32s} {'group':13s} {'n':>5s} {'per_cell':>9s} {'per_peak':>9s}")
for run in args.runs:
    te = np.load(f"{run}/test_ids.npy")
    pred = np.load(f"{run}/test_pred.npy").astype(np.float32)
    if groups is None:
        groups = np.array([ntv3_group(i) for i in te])
        print("peaks per group:", dict(zip(*np.unique(groups, return_counts=True))))
    y = Y_all[te].toarray()
    for g in ["ntv3_trained", "ntv3_unseen"]:
        m = groups == g
        pc, pp = scores(y[m], pred[m])
        print(f"{run:32s} {g:13s} {m.sum():5d} {pc:9.4f} {pp:9.4f}")