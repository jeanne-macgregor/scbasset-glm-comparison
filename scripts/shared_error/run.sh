#!/usr/bin/env bash
# Run whole error analysis on pre and post-trained ntv3 and scbasset
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../.."

split=test
compute_metrics=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split)
            if [[ $# -lt 2 ]]; then echo "Missing split" >&2; exit 2; fi
            split="$2"; shift 2 ;;
        --compute-metrics) compute_metrics=true; shift ;;
        --help|-h)
            echo "Usage: bash scripts/shared_error/run.sh [--split val|test] [--compute-metrics]"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$split" in val|test) ;; *) echo "Invalid split: $split" >&2; exit 2 ;; esac
export ANALYSIS_DIR="results/error_analysis_${split}"
export MPLBACKEND=Agg

if "$compute_metrics"; then
    python "$script_dir/02_compute_metrics.py" --split "$split"
fi
for level in peak cell; do
    if [[ ! -f "$ANALYSIS_DIR/per_${level}_metrics.csv" ]]; then
        echo "Missing $ANALYSIS_DIR/per_${level}_metrics.csv; run with --compute-metrics." >&2
        exit 1
    fi
done
for script in "$script_dir"/0[3-9]_*.py "$script_dir"/10_*.py; do
    echo "=== $(basename "$script") ==="
    python "$script"
done
