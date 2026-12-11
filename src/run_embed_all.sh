#!/bin/zsh
# W2V+kNN and SentBERT+kNN for the main-paper Tables 3 and 5 (full data, then Table 5's 5-shot column).
# Resumable: finished runs (scores.json) are skipped. Log: results/embed/run.log
cd "$(dirname "$0")/.."
PY=(.venv-embed/bin/python -I src/embed_knn.py)
LOG=results/embed/run.log
mkdir -p results/embed
export TOKENIZERS_PARALLELISM=false
SMALL=(R52 ohsumed 20news kirnews kinnews filipino_fixed filipino_as_paper swahili ag_news)
BIG=(dbpedia_test1000_seed0 sogou_test1000_seed0 yahoo_test1000_seed0)
for m in w2v sentbert; do
  for d in $SMALL $BIG; do
    $PY $m full $d 2>&1 | grep -E "^$m |Error|Traceback" >> $LOG || true
  done
done
for m in w2v sentbert; do
  for d in kinnews kirnews filipino_as_paper filipino_fixed swahili sogou; do
    $PY $m fewshot $d --shots 5 2>&1 | grep -E "^$m |Error|Traceback" >> $LOG || true
  done
done
echo "all done $(date)" >> $LOG
