#!/bin/zsh
# All fastText baseline runs: full data on every dataset, then the few-shot settings
# (Table 5 5-shot; Appendix D 5/10/50/100-shot). Log: results/baselines/fasttext_run.log
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I src/fasttext_baseline.py)
LOG=results/baselines/fasttext_run.log
: > $LOG
for d in R8 R52 ohsumed 20news filipino_fixed filipino_as_paper kirnews kinnews swahili ag_news; do
  $PY full $d >> $LOG 2>&1 || echo "FAILED $d" >> $LOG
done
for d in dbpedia yahoo sogou; do
  $PY full $d --sample ${d}_test1000_seed0 >> $LOG 2>&1 || echo "FAILED $d" >> $LOG
done
for d in kinnews kirnews filipino_as_paper filipino_fixed swahili; do
  $PY fewshot $d --shots 5 >> $LOG 2>&1 || echo "FAILED fewshot $d" >> $LOG
done
for d in ag_news dbpedia sogou; do
  $PY fewshot $d --shots 5 10 50 100 >> $LOG 2>&1 || echo "FAILED fewshot $d" >> $LOG
done
echo "all done $(date)" >> $LOG
