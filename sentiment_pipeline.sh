#!/usr/bin/env bash
# Full sentiment study: zero-shot + gradual randomization, four models, two judges.
# Resumable: every step skips work that is already saved, so re-running continues where it stopped.
#
#   bash sentiment_pipeline.sh            # everything
#   tail -f sentiment_outputs/pipeline_log.txt
set -uo pipefail
cd "$(dirname "$0")"
source venv/bin/activate

MODELS=(qwen3:0.6b qwen3:1.7b qwen3:8b llama3.1:8b)
OUT=sentiment_outputs
mkdir -p "$OUT"

[ -f sentiment_tasks.json ] || python3 sentiment_generate.py

echo "== 1. Models ($(date))"
python3 sentiment_run.py "${MODELS[@]}"
python3 sentiment_score.py "$OUT"/results_*.json

echo "== 2. Labels-aware judge, first 50 episodes ($(date))"
for m in "${MODELS[@]}"; do
  python3 sentiment_judge.py "$OUT/results_${m//:/_}.json" --mode labels --limit 50
done
python3 sentiment_score.py "$OUT"/results_*.json

echo "== 3. Blind pairwise judge, first 50 episodes, both orders ($(date))"
for m in "${MODELS[@]}"; do
  python3 sentiment_judge.py "$OUT/results_${m//:/_}.json" --mode pairwise --limit 50
done
python3 sentiment_score.py "$OUT"/results_*.json

echo "== Done ($(date))"
