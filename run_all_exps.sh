#!/bin/bash
########################################## DEMO #########################################
DATA_FILE="./data/original/3m.csv"
NAME="3m.csv"
OUT_DIR="results/final_results/"
./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE" -r 0.2 -o "$OUT_DIR" -n "$NAME" -s 0 -w 0 -a 1 -t 0
./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE" -r 0.2 -o "$OUT_DIR" -n "$NAME" -s 24 -w 168 -a 1 -t 0

DATA_FILE="./data/original/20m.csv"
NAME="20m.csv"
./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE" -r 0.2 -o "$OUT_DIR" -n "$NAME" -s 0 -w 0 -a 1 -t 0
./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE" -r 0.2 -o "$OUT_DIR" -n "$NAME" -s 24 -w 168 -a 0.1 -t 0


# ##################### DATA ANALYSIS ####################
# ./generate_analysis.sh "./data/original/3m.csv" "results/generate_analysis/3m/" "BQ" 0.7

