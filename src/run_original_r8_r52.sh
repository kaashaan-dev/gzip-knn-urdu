#!/bin/zsh
# Run the authors' unmodified original_codebase/main_text.py on R8 and R52.
#   A: direct run, accuracy as printed by the original code (--para)
#   B: --record, saving the full test x train NCD matrix for re-scoring
# Logs: results/<DS>/log_{direct,record}.txt (stdout); tqdm progress -> *.stderr
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MAIN=external/npc_gzip/original_codebase/main_text.py
export PYTHONWARNINGS=ignore

for DS in R8 R52; do
  OUT=results/$DS
  mkdir -p $OUT
  echo "[$DS] direct run started $(date)"
  { time $PY $MAIN --dataset $DS --data_dir data/processed/$DS --all_test --all_train \
      --para --output_dir $OUT ; } > $OUT/log_direct.txt 2> $OUT/log_direct.stderr
  grep -E "accuracy|spent" $OUT/log_direct.txt
  echo "[$DS] record run started $(date)"
  { time $PY $MAIN --dataset $DS --data_dir data/processed/$DS --all_test --all_train \
      --para --record --output_dir $OUT ; } > $OUT/log_record.txt 2> $OUT/log_record.stderr
  grep -c spent $OUT/log_record.txt
done
echo "all done $(date)"
