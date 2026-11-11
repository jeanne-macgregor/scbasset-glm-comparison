#!/bin/bash
# v1: compare all 6 transformer layers and the final U-Net output (mean pooling), 3 seeds
set -e
for seed in 0 1 2; do
  for feat in layer_1 layer_2 layer_3 layer_4 layer_5 layer_6 final_mean; do
    out=results/v1_${feat}_seed${seed}
    [ -f $out/metrics.json ] || python scripts/07_train_head.py --feature $feat --pool mean --seed $seed --out_dir $out
    [ -f $out/ari.json ] || python scripts/08_eval_cells.py --run_dir $out
  done
  out=results/control_random_seed${seed}
  [ -f $out/metrics.json ] || python scripts/07_train_head.py --control random --seed $seed --out_dir $out
  [ -f $out/ari.json ] || python scripts/08_eval_cells.py --run_dir $out
done
python scripts/09_summarize.py