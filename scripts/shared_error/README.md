# Shared-error analysis

Comparison of prediction difficulty across scBasset, pre-trained NTv3
and functionally post-trained NTv3 on held-out chromosomes, using
three seeds per model.

## Setup

Run from the repository root using the `head` Conda environment
(see the [main README](../../README.md)).

The analysis uses independently trained NTv3 heads with the same
architecture, hyperparameters and chromosome split as the main experiments,
using compact seven-bin embeddings.

## Reproduction

### 1. Train the NTv3 heads (if checkpoints are unavailable)

Requires `ntv3_pre_small.h5` and `ntv3_post_small.h5` in `data/processed/`,
containing the seven-bin embeddings exported from the original feature files.

```bash
for model in pre post; do
    for seed in 0 1 2; do
        python scripts/07_train_head.py \
            --emb data/processed/ntv3_${model}_small.h5 \
            --feature final_bins7 \
            --pool bins7 \
            --split_file data/processed/splits_chrom.h5 \
            --out_dir results/error_${model}_seed${seed} \
            --seed $seed \
            --adapter 64 \
            --bottleneck 32 \
            --lr 0.01 \
            --batch 128 \
            --patience 20
    done
done
```

### 2. Generate test predictions (if unavailable)

```bash
for model in pre post; do
    for seed in 0 1 2; do
        python scripts/shared_error/01_save_test_predictions.py \
            --run_dir "results/error_${model}_seed${seed}" || exit 1
    done
done
```

scBasset predictions are loaded from the existing
`results/scbasset_chrom_seed{0,1,42}/` runs.

### 3. Run the analysis

Compute AUROC from the saved predictions and generate all tables and figures:

```bash
bash scripts/shared_error/run.sh --split test --compute-metrics
```

If the per-peak and per-cell metrics already exist:

```bash
bash scripts/shared_error/run.sh --split test
```

Use `--split val` for validation on chromosome 16.

## Scripts

| Script | Purpose |
| --- | --- |
| `01_save_test_predictions.py` | Test prediction generation and validation checks |
| `02_compute_metrics.py` | Per-peak and per-cell AUROC across seeds |
| `03_peak_characterization.py` | Peak difficulty and accessibility |
| `04_cell_characterization.py` | Cell difficulty and metadata |
| `05_rank_agreement.py` | Raw, partial and stratified Spearman correlations |
| `06_overlap_monte_carlo.py` | Accessibility-matched overlap simulations |
| `07_overlap_thresholds.py` | Analytical overlap expectations and threshold sensitivity |
| `08_hardest_characterization.py` | Shared difficulty and adjusted cell-type enrichment |
| `09_donor_exposure.py` | Post-training donor exposure analysis |
| `10_shared_error_figure.py` | Combined rank agreement and overlap figure |

## Methodology

- **Difficulty:** observations ranked by mean AUROC across three seeds.
- **Accessibility:** fraction of positive labels across cells (per peak)
  or evaluated peaks (per cell).
- **Rank agreement:** Spearman correlations, partial correlations
  controlling for ranked accessibility, and correlations within
  accessibility quintiles.
- **Hardest-set overlap:** intersection size divided by the size of one
  hardest set. Accessibility-matched baselines preserve each model's
  hardest-set counts within accessibility quintiles. Analytical expectations
  and 1,000 Monte Carlo draws (seed 42) are used, with thresholds from
  5% to 20%.
- **Cell-type enrichment:** observed-to-expected counts of shared hardest
  cells, adjusted for accessibility and donor group.
- **Donor exposure:** comparison of donor groups exposed during NTv3
  post-training with the dataset's `other` group, classified as unexposed.
  This is not a donor-held-out evaluation of downstream training.

## Outputs

CSV tables and PNG figures are saved in `results/error_analysis_test/`
or `results/error_analysis_val/`, depending on the selected split.

The main figure is `shared_error_analysis.png`.