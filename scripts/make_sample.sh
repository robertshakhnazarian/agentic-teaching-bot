#!/usr/bin/env bash
# Generates examples/sample_output.md + latency numbers from a slide deck.
#   bash scripts/make_sample.sh path/to/lecture.pdf
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
SLIDES="${1:-examples/real_slides/RAG.pdf}"
python run_pipeline.py "$SLIDES" --duration 75 --audience "4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering" \
  --language English --email you@example.com --out examples/sample_output.md | tee examples/sample_run_log.txt
python dashboard.py
echo "Latency/steps are in examples/sample_run_log.txt; traces in logs/dashboard.html"
