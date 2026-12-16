# Shared-error analysis

Comparison of prediction difficulty across scBasset, pre-trained NTv3
and functionally post-trained NTv3 on held-out chromosomes, using
three seeds per model.

## Setup

Run from the repository root using the `head` Conda environment
(see the [main README](../../README.md)).

The analysis uses the same trained models as the main experiments:

- `results/final_pre_seed{0,1,2}/`
- `results/final_post_seed{0,1,2}/`
- `results/scbasset_chrom_seed{0,1,42}/`

Each run requires saved predictions, peak indices and `metrics.json`.

## Reproduction

If predictions are unavailable, generate them from the trained checkpoints
using `scripts/12_save_preds.py` for NTv3 and `scripts/11_eval_scbasset.py`
for scBasset, following the main README.

Compute AUROC from saved predictions and generate all analysis tables
and figures:

```bash
conda activate head
bash scripts/shared_error/run.sh --split test --compute-metrics
```

To regenerate analyses from existing metric CSVs:

```bash
bash scripts/shared_error/run.sh --split test
```

Use `--split val` for chromosome 16 instead of the test chromosomes
(8 and 9), provided validation predictions are available.

## Scripts

| Script | Purpose |
| --- | --- |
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
  controlling for accessibility, and correlations within accessibility
  quintiles.
- **Hardest-set overlap:** intersection size divided by the size of one
  hardest set. Accessibility-matched baselines preserve each model's
  hardest-set counts within accessibility quintiles. Analytical expectations
  and 1,000 Monte Carlo draws (seed 42) are used. Threshold sensitivity
  is assessed from 5% to 20%.
- **Cell-type enrichment:** observed-to-expected counts of shared hardest
  cells, adjusted for accessibility and donor group.
- **Donor exposure:** comparison of donor groups exposed during NTv3
  post-training with the dataset's `other` group, classified as unexposed.
  This is not a donor-held-out evaluation of downstream training.

## Outputs

CSV tables and PNG figures are saved in `results/error_analysis_test/`
or `results/error_analysis_val/`, depending on the selected split.

The main figure is `shared_error_analysis.png`.