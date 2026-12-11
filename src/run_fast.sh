#!/bin/zsh
# Neighbour search with src/fast_ncd.py (resumable: rerun to continue), then
# scoring with src/score_distances.py.
# Usage: src/run_fast.sh <NAME>   (data in data/processed/<NAME>)
# Outputs: results/<NAME>/fast/ (chunks, progress.log), results/<NAME>/scores.json
set -e
cd "$(dirname "$0")/.."
NAME=$1
PY=.venv/bin/python
mkdir -p results/$NAME
echo "[$NAME] fast run started $(date)"
$PY -I src/fast_ncd.py data/processed/$NAME results/$NAME/fast | tail -1
$PY -I src/score_distances.py data/processed/$NAME results/$NAME/fast results/$NAME/scores.json
echo "[$NAME] done $(date)"
