#!/bin/bash

DATA_FILE_="$1"
OUT_DIR="$2"
TARGET="$3"
RATIO="$4"

python src/src_python/generate_analysis.py "$DATA_FILE_" "$OUT_DIR" "$TARGET" "$RATIO"