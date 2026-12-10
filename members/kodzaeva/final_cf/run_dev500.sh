#!/bin/bash
set -eu
CF="$(cd -- "$(dirname -- "$0")" && pwd)"
: "${QWEN_PYTHON:?Set QWEN_PYTHON to the isolated Qwen Python executable}"
: "${QWEN_MODEL:?Set QWEN_MODEL to the pinned local snapshot directory}"
export PYTHONDONTWRITEBYTECODE=1
/usr/bin/time -p "$QWEN_PYTHON" -u "$CF/user_encoder.py" \
 --input "$CF/outputs/d500_input.json" --output "$CF/outputs/d500_run" \
 --model-path "$QWEN_MODEL" --full >> "$CF/outputs/d500_runtime.log" 2>&1
