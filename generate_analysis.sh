#!/bin/bash

DATA_FILE="$1"
OUT_DIR="$2"
TARGET="$3"
RATIO="$4"

python -u src/src_python/generate_analysis.py "$DATA_FILE" "$OUT_DIR" "$TARGET" "$RATIO"