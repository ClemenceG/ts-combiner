#!/bin/bash

##################### DATA ANALYSIS ####################
# ./generate_analysis.sh "./data/original/20m.csv" "results/analysis/20m/" "BQ" 0.7
./generate_analysis.sh "./results/3m_0.4_168_24_-1/results/" "results/analysis/res/" "BQ" 0.7

##################### RESULT ANALYSIS #####################
RES_DIR="results/3m_0.4_0_24_-1"
# ./generate_combination_analysis.sh "$RES_DIR" "BQ"
# 

##################### RUN ALL MODELS ####################
DATA_FILE_="./data/original/3m.csv"
NAME="3m.csv"
OUT_DIR="results/"
# ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.4 "$OUT_DIR" "$NAME" 0 "1"
# ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.4 "$OUT_DIR" "$NAME" 168 "1"
# ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.4 "$OUT_DIR" "$NAME" 168 0.8


# DATA_FILE_="./data/original/20m.csv"
# NAME="20m.csv"
# OUT_DIR="results/"
# ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.4 "$OUT_DIR" "$NAME" 0 "1"
# ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.4 "$OUT_DIR" "$NAME" 168 "1"
# ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.4 "$OUT_DIR" "$NAME" 168 0.8

# # ./run_all_models.sh "config_files/julia_multiple.yaml" #"config_files/python_multiple.yaml"

# DATA_FILE_="./data/original/3m.csv"
# NAME="3m.csv"
# for n in 0.4 0.5 0.6 0.7 0.8 0.85 0.9 0.95 ; do
# # for DATA_FILE_ in $(ls ./data/selected_mse/*.csv); do
#     OUT_DIR="results/3m_adap/$n/"
#     ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 168 "$n"
# done

# DATA_FILE_="./data/original/20m.csv"
# NAME="20m.csv"
# for n in 0.4 0.5 0.6 0.7 0.8 0.85 0.9 ; do
# # for DATA_FILE_ in $(ls ./data/selected_mse/*.csv); do
#     OUT_DIR="results/20m_adap/$n/"
#     ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 168 "$n"
# done
# # done
