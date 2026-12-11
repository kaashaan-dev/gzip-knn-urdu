#!/bin/zsh
# Trained neural baselines (src/neural_baselines.py), one step at a time:  src/run_neural.sh <step>
#   table3_small  lstm bilstm_attn han textcnn charcnn on R8, R52, Ohsumed, 20News      (Table 3)
#   table3_rcnn   rcnn on R8, R52, Ohsumed, 20News                                      (Table 3)
#   fixes         han with lr chosen on held-out training data (R8, R52, Ohsumed, 20News) and charcnn with
#                 patience 10 (Ohsumed, 20News); written to results/neural/han_lrsel and charcnn_patience10
#   table5        bilstm_attn han, full + 5-shot, on the Table 5 datasets (HAN full: lr selection) (Table 5)
#   ag_news       lstm bilstm_attn han textcnn charcnn rcnn on AG News                  (Table 3)
#   charcnn_lr [datasets]  charcnn with lr 1e-4 (default: ag_news) -> results/neural/charcnn_lr1e-4
#   urdu          all six non-pretrained models on urdu_raw, full + 5/10/50/100-shot    (Urdu novelty)
#   mbert_urdu    mbert on urdu_raw, full + 5/10/50/100-shot                            (Urdu novelty)
#   bert_table5   bert, mbert: KIRNEWS + Filipino full, 5-shot on all Table 5 datasets  (Table 5)
#   bert_fewshot20  bert, mbert 5-shot with 20 epochs instead of 5 (KIRNEWS, Filipino, Sogou; Urdu 5/10-shot)
#   bert_table3   bert on R8, R52, Ohsumed, 20News                                      (Table 3)
#   bert_big      bert, mbert on KINNEWS and Swahili full data (~40-50 min per epoch)   (Table 5)
# Every invocation is one session of at most 55 minutes: no run or epoch is started that would end later.
# Rerun the same step to continue: finished runs are skipped, paused runs resume from their last epoch.
# Log: results/neural/run.log
cd "$(dirname "$0")/.."
PY=(.venv-embed/bin/python -I src/neural_baselines.py)
LOG=results/neural/run.log
mkdir -p results/neural
SCRATCH=(lstm bilstm_attn han textcnn charcnn)
export NEURAL_DEADLINE=$(( $(date +%s) + 55 * 60 ))
INCOMPLETE=0
run() {
  if (( $(date +%s) >= NEURAL_DEADLINE - 120 )); then INCOMPLETE=1; return; fi
  # drop per-epoch lines and the library notices printed for every BERT run
  $PY "$@" 2>&1 | grep -vE "^  (epoch|resumed)|NotOpenSSLWarning|warnings.warn|newly initialized|TRAIN this model|tokenizers|To disable this warning|^	- " >> $LOG
  (( pipestatus[1] == 0 )) || INCOMPLETE=1
}
echo "== $1 started $(date)" >> $LOG
case $1 in
  table3_small) for m in $SCRATCH; do for d in R8 R52 ohsumed 20news; do run $m full $d; done; done ;;
  table3_rcnn)  for d in R8 R52 ohsumed 20news; do run rcnn full $d; done ;;
  fixes)        # HAN: lr chosen on held-out training data; charCNN: patience 10 where it never learned
    for d in R8 R52 ohsumed 20news; do run han full $d --lr-grid 0.001 0.003 0.01 --out results/neural/han_lrsel; done
    for d in ohsumed 20news; do run charcnn full $d --patience 10 --out results/neural/charcnn_patience10; done ;;
  table5)
    # HAN full data with lr chosen on held-out training data (as in "fixes"); few-shot uses the paper's lr 0.01
    TABLE5=(kinnews kirnews filipino_fixed filipino_as_paper swahili)
    for d in $TABLE5; do run han full $d --lr-grid 0.001 0.003 0.01 --out results/neural/han_lrsel; done
    for m in han bilstm_attn; do
      for d in $TABLE5 sogou_test1000_seed0; do run $m fewshot $d --shots 5; done
    done
    for d in $TABLE5; do run bilstm_attn full $d; done ;;
  ag_news)      for m in $SCRATCH rcnn; do run $m full ag_news; done ;;
  charcnn_lr)   # charCNN at lr 1e-4 where lr 1e-3 stayed at chance; AG News first (the test), then the others
    for d in ${@[2,-1]:-ag_news}; do run charcnn full $d --lr 0.0001 --out results/neural/charcnn_lr1e-4; done ;;
  urdu)
    # full data: as Table 3/5, with HAN's lr and charCNN's lr chosen on held-out training data
    for m in lstm bilstm_attn textcnn rcnn; do run $m full urdu_raw; done
    run han full urdu_raw --lr-grid 0.001 0.003 0.01 --out results/neural/han_lrsel
    run charcnn full urdu_raw --lr-grid 0.001 0.0001 --out results/neural/charcnn_lrsel
    for m in $SCRATCH rcnn; do run $m fewshot urdu_raw --shots 5 10 50 100; done ;;
  mbert_urdu)   run mbert full urdu_raw; run mbert fewshot urdu_raw --shots 5 10 50 100 ;;
  bert_table5)  # the smaller Table 5 datasets full, all six 5-shot; KINNEWS / Swahili full are in bert_big
    for m in bert mbert; do
      for d in kirnews filipino_fixed filipino_as_paper; do run $m full $d; done
      for d in kinnews kirnews filipino_fixed filipino_as_paper swahili sogou_test1000_seed0; do
        run $m fewshot $d --shots 5
      done
    done ;;
  bert_fewshot20)  # sensitivity check: 5 epochs = 10-25 updates in 5-shot; same settings with 20 epochs,
                   # on the datasets with small test sets only (prediction dominates the cost)
    for m in bert mbert; do
      for d in kirnews filipino_fixed filipino_as_paper sogou_test1000_seed0; do
        run $m fewshot $d --shots 5 --epochs 20 --out results/neural/${m}_fewshot20ep
      done
    done
    run mbert fewshot urdu_raw --shots 5 10 --epochs 20 --out results/neural/mbert_fewshot20ep ;;
  bert_table3)  for d in R8 R52 ohsumed 20news; do run bert full $d; done ;;
  bert_big)     for m in bert mbert; do for d in kinnews swahili; do run $m full $d; done; done ;;
  *) echo "unknown step $1"; exit 1 ;;
esac
if (( INCOMPLETE )); then
  echo "== $1 session ended $(date): NOT complete, rerun the step to continue" >> $LOG
else
  echo "== $1 COMPLETE $(date)" >> $LOG
fi
