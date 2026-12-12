#!/usr/bin/env bash
# Thinking-mode extension of the sentiment study (qwen3 models only; llama3.1 has no thinking mode).
# Waits for sentiment_pipeline.sh to finish so the two don't share the GPU, then:
#   qwen3:8b     50 episodes x 5 conditions (about 60 s per call) + labels-aware judge
#   qwen3:0.6b, qwen3:1.7b   10 episodes x 5 conditions: their traces tend to loop over the
#                word list until the 8192-token limit, so this only documents how often.
# Resumable like the main pipeline.
#
#   bash sentiment_think.sh
#   tail -f sentiment_outputs/think_log.txt
set -uo pipefail
cd "$(dirname "$0")"
source venv/bin/activate
OUT=sentiment_outputs
CONDS=(clean flip_025 flip_050 random zeroshot)

while pgrep -f "sentiment_pipeline.sh" > /dev/null; do sleep 60; done

echo "== Thinking runs ($(date))"
python3 sentiment_run.py qwen3:8b --think --limit 50 --conditions "${CONDS[@]}"
python3 sentiment_run.py qwen3:1.7b qwen3:0.6b --think --limit 10 --conditions "${CONDS[@]}"

echo "== Labels-aware judge on qwen3:8b thinking explanations ($(date))"
python3 sentiment_judge.py "$OUT/results_qwen3_8b_think.json" --mode labels --limit 50 --conditions "${CONDS[@]}"

python3 sentiment_score.py "$OUT"/results_*.json
echo "== Done ($(date))"
