# Can a frozen DNA language model replace scBasset's CNN?

BMCS 4480 final project. Sumin Hong, Jeanne MacGregor.

This repository replaces scBasset's convolutional sequence encoder with a frozen
Nucleotide Transformer v3 (NTv3, 100M) and compares the two under one held-out-chromosome
split, with scBasset retrained on the same split, a random-feature control, three seeds and
bootstrap confidence intervals.

Repository: https://github.com/jeanne-macgregor/scbasset-glm-comparison

---

## 1. System requirements

| | |
|---|---|
| OS | Linux (tested on Debian 12, Google Cloud Compute Engine) |
| GPU | One NVIDIA T4 (16 GB). CUDA 12 for the NTv3 environment |
| Disk | 100 GB. The pre-trained NTv3 feature file alone is 24 GB |
| RAM | 16 GB |
| Package manager | conda (Miniconda) |

Everything also runs on CPU, but NTv3 feature extraction would take many hours instead of
about 41 minutes.

---

## 2. Environments

Three conda environments are needed, because scBasset pins TensorFlow 2.8 under Python 3.7
while NTv3 needs Python 3.11 and JAX. Exact package versions are frozen in `environments/`.

| Environment | Used for | Core packages |
|---|---|---|
| `scbasset` | scBasset training and evaluation, sequence extraction (`pysam`) | Python 3.7, TensorFlow 2.8.0, leidenalg 0.8.10, protobuf 3.20.3 |
| `ntv3` | NTv3 feature extraction | Python 3.11, JAX 0.5.3 (cuda12), flax 0.10.4, numpy<2, CPU torch |
| `head` | head training, evaluation, figures | Python 3.11, PyTorch (CUDA), anndata, h5py, scikit-learn, scanpy, leidenalg, igraph, pyliftover |

### Creating them

```bash
# scbasset (conda-forge only; the default channels require a ToS acceptance)
conda create -n scbasset -c conda-forge --override-channels python=3.7 -y
conda activate scbasset
pip install -r external/scBasset/requirements-with-version.txt   # minus leidenalg, jupyterlab
pip install leidenalg==0.8.10 protobuf==3.20.3

# ntv3
conda create -n ntv3 -c conda-forge --override-channels python=3.11 -y
conda activate ntv3
pip install "jax[cuda12]==0.5.3" flax==0.10.4 "numpy<2"
git clone https://github.com/instadeepai/nucleotide-transformer-v3 external/ntv3
cd external/ntv3 && git checkout 2dc37b8 && pip install -e . --no-deps && cd -

# head
conda create -n head -c conda-forge --override-channels python=3.11 -y
conda activate head
pip install torch anndata h5py scikit-learn pandas scanpy leidenalg igraph pyliftover
```

**The NTv3 commit pin matters.** The repository was restructured after our work and later
revisions can no longer load the 100M checkpoints. Keep `2dc37b8`.

**Hugging Face access.** `NTv3_100M_pre` and `NTv3_100M_post` are gated. Accept the terms
for both on Hugging Face, then run `hf auth login` inside the `ntv3` environment. Do not
place the token in any file in this repository.

Reproducing the exact environments instead of building them from scratch:

```bash
pip install -r environments/<name>_requirements.txt
```

The three files are `scbasset_requirements.txt`, `ntv3_requirements.txt` and
`head_requirements.txt`.

---

## 3. Input data

None of these files are in the repository (`.gitignore` excludes `*.h5`, `*.h5ad`, `*.npz`,
`*.fa*`, `*.pt`, `*.npy`). Download them into the paths below before running anything.

| File | Path | Source |
|---|---|---|
| Buenrostro 2018 scATAC-seq, processed | `data/raw/buenrostro/buen_ad_sc.h5ad` | scBasset tutorial data (Yuan & Kelley 2022). 2,034 cells, 103,151 peaks, hg19, peaks accessible in <1% of cells already removed |
| 10x PBMC multiome scATAC-seq, processed | `data/raw/pbmc/pbmc_ad.h5ad` | 10x Genomics "PBMC from a Healthy Donor - Granulocytes Removed Through Cell Sorting (3k)", Single Cell Multiome ATAC + Gene Expression (reference 6), as processed and distributed with scBasset. 2,714 cells, 27,150 peaks, hg38 |
| hg19 reference genome | `data/genome/hg19.fa` (+ `.fai`) | UCSC |
| hg38 reference genome | `data/genome/hg38.fa` (+ `.fai`) | UCSC |
| Borzoi genome folds | `data/raw/sequences_human.bed.gz` | Borzoi (Linder et al.), used to label test peaks as seen or unseen by NTv3's post-training |
| hg19 to hg38 chain file | `data/genome/hg19ToHg38.over.chain.gz` | UCSC |

The two processed AnnData files come from the scBasset repository's tutorial data:

```bash
mkdir -p data/raw/buenrostro data/raw/pbmc
wget -P data/raw/buenrostro https://storage.googleapis.com/scbasset_tutorial_data/buen_ad_sc.h5ad
wget -P data/raw/pbmc https://storage.googleapis.com/scbasset_tutorial_data/pbmc_ad.h5ad
```

Index each FASTA once with `samtools faidx` (available in the `scbasset` environment).

---

## 4. Output files

| Path | Contents |
|---|---|
| `data/processed/splits_chrom.h5`, `splits_random.h5` | train / validation / test peak indices |
| `data/processed/seqs_1536.h5` | 1,536 bp one-hot codes centered on each peak |
| `data/processed/ntv3_100M_pre_1536.h5` | NTv3 pre-trained features (24 GB: all six transformer layers plus the final output) |
| `data/processed/ntv3_100M_post_1536.h5` | NTv3 post-trained features (final output only) |
| `data/processed/pbmc_ntv3_pre.h5`, `pbmc_ntv3_post.h5` | the same for PBMC |
| `results/<run>/` | one folder per run: `metrics.json`, `history.csv`, `model.pt`, `cell_embeddings.npy`, `val_pred.npy`, `test_pred.npy`, `ari.json` |
| `results/extra_stats.json` | depth floor, bootstrap intervals, breakdowns |
| `figures/` | `fig1_iteration`, `fig2_umap`, `fig3_depth_floor`, `fig4_breakdowns` (png and pdf) |
| `logs/` | run logs |

Run-folder naming: `final_{control,pre,post}_seed{0,1,2}` are the final test runs,
`v1_*`, `v3a_*`, `v4_*`, `v5_*` the iteration runs, `scbasset_chrom_seed{0,1,42}` scBasset,
and `pbmc_*` the PBMC check.

---

## 5. Scripts

Run from the repository root with the environment named in each row.

| Script | Env | What it does |
|---|---|---|
| `scripts/01_check_genome_and_split.py` | scbasset | Sanity checks: peak counts per chromosome, nonstandard contigs, peak coordinates against the hg19 FASTA |
| `scripts/02_make_splits.py` | head | Writes the chromosome split (val chr16; test chr8, chr9) and scBasset's original random 90/5/5 split |
| `scripts/03_extract_sequences.py` | scbasset | Extracts 1,536 bp centered on each peak, padding with N at contig ends |
| `scripts/04_preprocess_scbasset.py` | scbasset | scBasset preprocessing using a precomputed split file |
| `scripts/05_ntv3_smoke_test.py` | ntv3 | Loads NTv3, prints output shapes and timing on 1,000 peaks |
| `scripts/06_extract_ntv3.py` | ntv3 | Runs NTv3 once over all peaks, forward and reverse-complement, averages the strands, pools to 16 bp bins on the GPU, writes float16 HDF5 |
| `scripts/07_train_head.py` | head | Trains the prediction head on cached features; also the random-feature control |
| `scripts/08_eval_cells.py` | head | Leiden clustering of cell embeddings, resolution tuned to nine clusters, ARI against FACS labels (UNK excluded) |
| `scripts/09_summarize.py` | head | Collects `metrics.json` across runs into one table, grouped by configuration with mean and standard deviation over seeds |
| `scripts/10_train_scbasset.py` | scbasset | Trains scBasset on the same split and the same early-stopping metric |
| `scripts/11_eval_scbasset.py` | scbasset | Evaluates scBasset and saves its predictions and cell embeddings |
| `scripts/12_save_preds.py` | head | Rebuilds a trained head from `model.pt` and saves validation and test predictions; re-scores them against `metrics.json` as a check |
| `scripts/13_fold_eval.py` | head | Lifts each test peak center hg19 to hg38, assigns it to a Borzoi fold, and reports AUROC on seen against unseen regions |
| `scripts/14_figures.py` | head | Figures 1 (iteration) and 2 (UMAP) |
| `scripts/15_extra_analysis.py` | head | Depth floor, bootstrap intervals, peak-frequency and cell-type breakdowns, Figures 3 and 4 |
| `scripts/16_pbmc_summary.py` | head | PBMC validation and test summaries, plus Buenrostro restricted to peaks accessible in at least 5% of cells |
| `scripts/17_export_small.py` | head | Exports the pooled features actually used by the head (`final_mean`, seven-bin `final`) as a small float16 file |
| `scripts/18_pbmc_fold_eval.py` | head | Joint region-and-donor control: splits PBMC test peaks by Borzoi fold (no liftover, PBMC is hg38) and reports gain above floor in each group |
| `scripts/run_v1.sh` | head | Loops the v1 layer sweep over three seeds, skipping finished runs |
| `scripts/shared_error/run.sh` | head | Shared-error analysis: rank agreement, accessibility-matched overlap, cell-type enrichment and donor exposure. See [shared-error README](scripts/shared_error/README.md) |


### Key parameters

`scripts/06_extract_ntv3.py`

| Flag | Default | Meaning |
|---|---|---|
| `--model` | | `NTv3_100M_pre` or `NTv3_100M_post` |
| `--seqs` | | input sequence HDF5 from script 03 |
| `--out` | | output HDF5 |
| `--post` | off | load the post-trained checkpoint (adds the human species token) |
| `--final_only` | off | save only the final output, not the six transformer layers. Use this unless you need the layer sweep: it cuts the file from 24 GB to about 1 GB |
| `--batch` | 50 | sequences per forward pass |
| `--pool_bp` | 16 | bin width for the saved final output |

`scripts/07_train_head.py`

| Flag | Default | Meaning |
|---|---|---|
| `--emb` | | NTv3 feature HDF5 |
| `--feature` | `final_mean` | `final_mean`, `final_bins` or `layer_k` |
| `--pool` | `mean` | `mean` (one vector per peak) or `bins7` (seven 192 bp bins) |
| `--split_file` | | split HDF5 from script 02 |
| `--control` | `none` | `random` replaces the features with standard normal noise |
| `--adapter` | 0 | bottleneck width of the residual adapter; 64 in the final configuration |
| `--bottleneck` | 32 | peak embedding size, as in scBasset |
| `--lr` | 0.01 | Adam learning rate, as in scBasset |
| `--batch` | 128 | |
| `--patience` | 20 | early stopping on validation mean per-cell AUROC |
| `--monitor` | `val` | `val` or `train`. Use `val` |
| `--eval_test` | off | also evaluate on the test chromosomes. Use once, at the end |
| `--seed` | 0 | |

---

## 6. Reproducing the results

The whole pipeline takes a few hours, most of it NTv3 feature extraction. Run long steps
under `tmux`.

```bash
cd ~/scbasset-glm-comparison

# 1. splits and sequences
conda activate head
python scripts/02_make_splits.py --ad_file data/raw/buenrostro/buen_ad_sc.h5ad \
    --prefix data/processed/splits
conda activate scbasset
python scripts/03_extract_sequences.py --ad_file data/raw/buenrostro/buen_ad_sc.h5ad \
    --fasta data/genome/hg19.fa --seq_len 1536 --out data/processed/seqs_1536.h5

# 2. NTv3 features (about 41 min each on one T4)
conda activate ntv3
python scripts/06_extract_ntv3.py --model NTv3_100M_pre \
    --seqs data/processed/seqs_1536.h5 --out data/processed/ntv3_100M_pre_1536.h5
python scripts/06_extract_ntv3.py --model NTv3_100M_post --post --final_only \
    --seqs data/processed/seqs_1536.h5 --out data/processed/ntv3_100M_post_1536.h5

# 3. random-feature control and the iteration configurations (three seeds each)
conda activate head
for s in 0 1 2; do
  python scripts/07_train_head.py --emb data/processed/ntv3_100M_pre_1536.h5 \
      --split_file data/processed/splits_chrom.h5 --control random --seed $s \
      --out_dir results/final_control_seed$s --eval_test
done
bash scripts/run_v1.sh                      # v1: which NTv3 output to use
# v3a: --feature final_bins --pool bins7
# v4:  --feature final_bins --pool bins7 --adapter 64
# v5:  the same flags, with --emb pointing at the post-trained features

# 4. scBasset on the same split
conda activate scbasset
for s in 0 1 42; do python scripts/10_train_scbasset.py --seed $s; done
python scripts/11_eval_scbasset.py

# 5. evaluation and figures
conda activate head
python scripts/08_eval_cells.py          # ARI
python scripts/09_summarize.py           # summary table
python scripts/12_save_preds.py          # predictions for the analyses below
python scripts/13_fold_eval.py           # seen against unseen NTv3 regions
python scripts/15_extra_analysis.py      # depth floor, bootstrap CIs, breakdowns
python scripts/14_figures.py             # iteration and UMAP figures

# 6. PBMC donor check (repeat steps 1 to 3 with the PBMC data and hg38)
python scripts/16_pbmc_summary.py
```

### Expected numbers

If the pipeline reproduces, `scripts/15_extra_analysis.py` prints:

```
Random         seeds 3  per-cell 0.4977  per-peak 0.7087
Pre-trained    seeds 3  per-cell 0.7239  per-peak 0.7169
Post-trained*  seeds 3  per-cell 0.7745  per-peak 0.7434
scBasset       seeds 3  per-cell 0.7638  per-peak 0.7412

A. depth-only per-peak AUROC (no training): 0.7109
   random-control per-peak AUROC:           0.7087
   Spearman(random-control cell bias, depth): 0.997
```

ARI (mean over three seeds): pre-trained 0.22, post-trained 0.53, scBasset 0.51.

---

## 7. Notes and known issues

- **Run everything from the repository root**, not from `scripts/`, and activate the right
  environment first. Relative paths such as `results/` and `figures/` assume the root.
- **`scanpy` fails in the `scbasset` environment** (a `scipy` `csr_array` incompatibility).
  Run the ARI step in the `head` environment.
- **Early stopping.** An earlier version monitored a pooled AUROC, which rewards sequencing
  depth. Every affected run was redone with the mean per-cell AUROC; the old runs are kept
  under `results_old/` for reference.
- **XLA out-of-memory warnings** on the final batch of size 1 during feature extraction are
  harmless.
- **Disk.** Extracting the pre-trained features with all layers needs 24 GB free. Use
  `--final_only` unless you are rerunning the layer sweep.
- **Stopping the VM** from inside it fails for lack of scope. Run
  `gcloud compute instances stop <name> --zone <zone>` from your own machine, or
  `sudo poweroff` inside the VM.

---

## 8. References

1. Yuan, H. & Kelley, D. R. scBasset: sequence-based modeling of single-cell ATAC-seq using
   convolutional neural networks. *Nature Methods* 19, 1088-1096 (2022).
   doi:10.1038/s41592-022-01562-8
2. Buenrostro, J. D. et al. Integrated single-cell analysis maps the continuous regulatory
   landscape of human hematopoietic differentiation. *Cell* 173, 1535-1548 (2018).
   doi:10.1016/j.cell.2018.03.074
3. Boshar, S. et al. A foundational model for joint sequence-function multi-species modeling
   at scale for long-range genomic prediction (NTv3). bioRxiv v1 (2025).
   doi:10.64898/2025.12.22.695963
4. Linder, J. et al. Predicting RNA-seq coverage from DNA sequence as a unifying model of
   gene regulation (Borzoi). *Nature Genetics* (2025). doi:10.1038/s41588-024-02053-6
5. Sun, C. et al. A comprehensive benchmark and guide for sequence-function interpretable
   deep learning models in genomics. bioRxiv (2025). doi:10.1101/2025.01.06.631405
6. 10x Genomics. PBMC from a Healthy Donor - Granulocytes Removed Through Cell Sorting (3k),
   Single Cell Multiome ATAC + Gene Expression.
   https://www.10xgenomics.com/datasets/pbmc-from-a-healthy-donor-granulocytes-removed-through-cell-sorting-3-k-1-standard-2-0-0
   Processed version distributed with scBasset (https://github.com/calico/scBasset;
   file: https://storage.googleapis.com/scbasset_tutorial_data/pbmc_ad.h5ad).
