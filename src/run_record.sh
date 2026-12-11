#!/bin/zsh
# Record the full test x train NCD matrix with the authors' unmodified
# main_text.py (--record), then score it with src/score_distances.py.
# One recording pass gives both of the original code's accuracies
# (original_direct = --para path, original = --score path) plus our corrections.
# Usage: src/run_record.sh <NAME> <LOADER: R8|R52|20News|custom> [CLASS_NUM]
# Logs: results/<NAME>/log_record.{txt,stderr}; scores: results/<NAME>/scores.json
set -e
cd "$(dirname "$0")/.."
NAME=$1 LOADER=$2 CLASS_NUM=${3:-5}
PY=.venv/bin/python
export PYTHONWARNINGS=ignore
# Keep sklearn's 20News cache inside the project (default is ~/scikit_learn_data)
export SCIKIT_LEARN_DATA=$PWD/data/raw/sklearn
mkdir -p results/$NAME

echo "[$NAME] record run started $(date)"
{ time $PY external/npc_gzip/original_codebase/main_text.py --dataset $LOADER --class_num $CLASS_NUM \
    --data_dir data/processed/$NAME --all_test --all_train --para --record \
    --output_dir results/$NAME ; } > results/$NAME/log_record.txt 2> results/$NAME/log_record.stderr
tail -1 results/$NAME/log_record.stderr
$PY -I src/score_distances.py data/processed/$NAME results/$NAME/distance/$LOADER/gzip results/$NAME/scores.json
echo "[$NAME] done $(date)"
