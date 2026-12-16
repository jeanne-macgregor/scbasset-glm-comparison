#!/usr/bin/env bash
# Assemble the Courseworks submission folder and compress it.
#
# Put the final report PDF (and optionally the LaTeX source zip) in
# ~/scbasset-glm-comparison/submission_in/ first, then run:
#
#     bash make_submission.sh
#
# Large regenerable files (NTv3 features, per-run .npy predictions, genome
# FASTA, AnnData inputs) are left out. The README documents how to download the
# public inputs and how to regenerate the rest.

set -euo pipefail

REPO="$HOME/scbasset-glm-comparison"
NAME="BMCS4480_Hong_MacGregor_FinalProject"
OUT="$HOME/$NAME"

cd "$REPO"

rm -rf "$OUT"
mkdir -p "$OUT"

# 1. Report, and the LaTeX source if it was placed in submission_in/
if compgen -G "submission_in/*" > /dev/null; then
    cp submission_in/* "$OUT"/
else
    echo "WARNING: submission_in/ is empty, so no report PDF is included."
fi

# 2. Source code, environments and the README
cp -r scripts environments "$OUT"/
cp README.md "$OUT"/

# 3. Figures
mkdir -p "$OUT/figures"
find figures -maxdepth 1 -type f \( -name '*.png' -o -name '*.pdf' -o -name '*.svg' \) \
    -exec cp {} "$OUT/figures/" \;

# 4. Output files, small text formats only. Per-run .npy predictions and the
#    HDF5 feature files are regenerable and too large to submit.
find results -maxdepth 2 -type f \( -name '*.json' -o -name '*.csv' \) -print0 |
    while IFS= read -r -d '' f; do
        mkdir -p "$OUT/$(dirname "$f")"
        cp "$f" "$OUT/$(dirname "$f")/"
    done

# 5. Repository pointer, so the graders can get the full history and the
#    files left out here.
{
    echo "Public repository"
    echo "  https://github.com/jeanne-macgregor/scbasset-glm-comparison"
    echo
    echo "Commit submitted"
    echo "  $(git rev-parse HEAD)"
    echo "  branch $(git rev-parse --abbrev-ref HEAD), $(git log -1 --format=%cd)"
    echo
    echo "Not included in this archive, with the reason"
    echo "  data/genome/*.fa            public reference genomes, see README section 3"
    echo "  data/raw/*.h5ad             public datasets, see README section 3"
    echo "  data/processed/*.h5         NTv3 features, regenerate with scripts/06"
    echo "  results/*/\*.npy             per-run predictions and embeddings,"
    echo "                              regenerate with scripts/12"
} > "$OUT/GIT_AND_OMITTED.txt"

# 6. Compress
cd "$HOME"
rm -f "$NAME.zip"
zip -qr "$NAME.zip" "$NAME"

echo
echo "Contents:"
find "$OUT" -maxdepth 2 -type d | sed "s|$HOME/||" | sort
echo
echo "Files: $(find "$OUT" -type f | wc -l)"
du -sh "$OUT"
ls -lh "$HOME/$NAME.zip"
