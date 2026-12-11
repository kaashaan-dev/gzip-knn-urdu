#!/bin/zsh
# Urdu novelty: gzip + kNN on four text versions, full split and few-shot (5/10/50/100 per class, seeds 0-4).
#   raw        data/processed/urdu_raw, UTF-8
#   normalized data/processed/urdu_norm, UTF-8
#   encoded    data/processed/urdu_raw, single-byte encoding (its byte_table.json)
#   both       data/processed/urdu_norm, single-byte encoding
# Results: results/urdu/<version>/full/ and results/urdu/<version>/fewshot/
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for spec in raw:urdu_raw: normalized:urdu_norm: encoded:urdu_raw:table both:urdu_norm:table; do
  v=${spec%%:*}; rest=${spec#*:}; ds=${rest%%:*}; mode=${rest#*:}
  extra=()
  [[ $mode == table ]] && extra=(--byte-table data/processed/$ds/byte_table.json)
  out=results/urdu/$v/full
  if [[ ! -f $out/scores.json ]]; then
    $PY -I src/fast_ncd.py data/processed/$ds $out/fast $extra > /dev/null
    $PY -I src/score_distances.py data/processed/$ds $out/fast $out/scores.json > /dev/null
  fi
  $PY -I src/fewshot.py --datasets $ds --shots 5 10 50 100 --results-group urdu/$v/fewshot $extra > /dev/null
  echo "$v done"
done
