#!/bin/bash
set -eu
CF="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
"$CF/.venv/bin/python" "$CF/evaluate_500.py" --input "$CF/outputs/d500_input.json" \
 --teaching-input "$CF/outputs/d_input.json" --run "$CF/outputs/d500_run" \
 --output "$CF/outputs/d500_metrics"
