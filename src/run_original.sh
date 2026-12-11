#!/bin/zsh
# Run the authors' unmodified original_codebase/main_text.py on one dataset
# already converted to data/processed/<NAME>/{train,test}.txt.
#   A: direct run, accuracy as printed by the original code (--para)
#   B: --record, saving the full test x train NCD matrix for re-scoring
# Usage: src/run_original.sh <NAME> <LOADER: R8|R52|custom> [CLASS_NUM]
# Logs: results/<NAME>/log_{direct,record}.txt (stdout); tqdm progress -> *.stderr
set -e
cd "$(dirname "$0")/.."
NAME=$1 LOADER=$2 CLASS_NUM=${3:-5}
PY=.venv/bin/python
MAIN=external/npc_gzip/original_codebase/main_text.py
ARGS=(--dataset $LOADER --class_num $CLASS_NUM --data_dir data/processed/$NAME
      --all_test --all_train --para --output_dir results/$NAME)
export PYTHONWARNINGS=ignore
# Keep sklearn's 20News cache inside the project (default is ~/scikit_learn_data)
export SCIKIT_LEARN_DATA=$PWD/data/raw/sklearn
mkdir -p results/$NAME

echo "[$NAME] direct run started $(date)"
{ time $PY $MAIN $ARGS ; } > results/$NAME/log_direct.txt 2> results/$NAME/log_direct.stderr
grep -E "accuracy|spent" results/$NAME/log_direct.txt
echo "[$NAME] record run started $(date)"
{ time $PY $MAIN $ARGS --record ; } > results/$NAME/log_record.txt 2> results/$NAME/log_record.stderr
# The record run writes into results/<NAME>/distance/<LOADER>/gzip
echo "[$NAME] done $(date)"
