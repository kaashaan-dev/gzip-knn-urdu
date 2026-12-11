#!/bin/zsh
# fastText few-shot runs only (Table 5 5-shot; Appendix D 5/10/50/100-shot), with per-(dataset, n)
# learning-rate selection. Log: results/baselines/fasttext_fewshot_run.log
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I src/fasttext_baseline.py)
LOG=results/baselines/fasttext_fewshot_run.log
: > $LOG
rm -f results/baselines/fasttext_fewshot.json
for d in kinnews kirnews filipino_as_paper filipino_fixed swahili; do
  $PY fewshot $d --shots 5 >> $LOG 2>&1 || echo "FAILED fewshot $d" >> $LOG
done
for d in ag_news dbpedia sogou; do
  $PY fewshot $d --shots 5 10 50 100 >> $LOG 2>&1 || echo "FAILED fewshot $d" >> $LOG
done
echo "all done $(date)" >> $LOG
