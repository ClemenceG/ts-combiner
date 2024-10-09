#!/bin/bash

##################### DATA ANALYSIS ####################
# ./generate_analysis.sh "./data/original/20m.csv" "results/analysis/20m/" "BQ" 0.7
# ./generate_analysis.sh "./data/original/3m.csv" "results/analysis/3m/" "BQ" 0.7
# ./generate_analysis.sh "./results/3m_0.4_168_24_-1/results/" "results/analysis/res/" "BQ" 0.7

##################### RESULT ANALYSIS #####################
RES_DIR="results/3m_0.4_0_24_-1"
# ./generate_combination_analysis.sh "$RES_DIR" "BQ"
# 

##################### RUN ALL MODELS ####################
DATA_FILE_="./data/original/3m.csv"
NAME="3m.csv"
OUT_DIR="results/3m_split/"
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 0 "1" "peak"
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 "1" 0
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 168 "1"
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 168 0.8


DATA_FILE_="./data/original/20m.csv"
NAME="20m.csv"
OUT_DIR="results/20m_split/"
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 0 "1" "peak"
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 0 "1" 1
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 168 "1"
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 168 0.8

# # ./run_all_models.sh "config_files/julia_multiple.yaml" #"config_files/python_multiple.yaml"

##################### DIFFERENT STEP ####################
# DATA_FILE_="./data/original/3m.csv"
# NAME="3m.csv"
# for n in 0 24 48 168; do
#     OUT_DIR="results/3m_step/"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 1 0 "$n"
# done
# DATA_FILE_="./data/original/20m.csv"
# NAME="20m.csv"
# for n in 0 24 48 168; do
#     OUT_DIR="results/20m_step/"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 1 0 "$n"
# done

# CONFIG_FILE="$1"
# DATA_FILE="$2"
# TRAIN_RATIO="$3"
# OUTPUT_DIR="$4"
# NAME="$5"
# TRAIN_WINDOW="$6"
# ADAP_UPDATE="$7"
# SPLIT_DAYS="$8"
# STEP="$9

DATA_FILE_="./data/original/3m.csv"
# DATA_FILE_="./data/original/puisclim_cm1.csv"
NAME="3m.csv"
OUT_DIR="results/3m_static/"
# ./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE_" -r 0.2  -o "$OUT_DIR" -n "$NAME" -w 0 -a 1 -s 0 -t 0
# ./run_all_models.sh "config_files/config.yaml" 


# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 0 480
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 1 "$OUT_DIR" "$NAME" 0 0 0 0

# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 0 0 0


# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 1 0
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "peak" 0

DATA_FILE_="./data/original/20m.csv"
NAME="20m.csv"
OUT_DIR="results/20m_static/"
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 0 0
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 1 0
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "peak" 0


##################### DIFFERENT ADAPTIVE UPDATE ####################
# DATA_FILE_="./data/original/3m.csv"
# NAME="3m.csv"
# for n in 0.1 0.3 0.4 0.6 0.8 0.85 0.9 0.95 1; do
#     OUT_DIR="results/3m_adap/$n/"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 "$n" 0 
# done
# DATA_FILE_="./data/original/20m.csv"
# NAME="20m.csv"
# for n in 0.1 0.3 0.4 0.6 0.8 0.85 0.9 0.95 1; do
#     OUT_DIR="results/20m_adap/$n/"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 "$n" 0
# done

##################### DIFFERENT TRAIN WINDOWS ####################
# DATA_FILE_="./data/original/3m.csv"
# NAME="3m.csv"
# for n in 0 168 ; do
# # for DATA_FILE_ in $(ls ./data/selected_mse/*.csv); do
#     OUT_DIR="results/3m_window/"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" "$n" "1" 0
# done

# DATA_FILE_="./data/original/20m.csv"
# NAME="20m.csv"
# for n in 0 168 ; do
#     OUT_DIR="results/20m_window/"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" "$n" "1" 0
# done

##################### DIFFERENT SPLIT DAYS ####################
# DATA_FILE_="./data/original/3m.csv"
# NAME="3m.csv"
# for n in 0 1 2 3 4 6 12 ; do
#     OUT_DIR="results/3m_split/"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 1 "$n"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "$n"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "$n" 0
# done
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 "1" "peak"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "peak"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "peak" 0

##################### DIFFERENT NB OF MODELS ####################
FOLDER="./data/selected_mse/"
OUT_DIR="results/selected_mse/"
for DATA_FILE in $(ls $FOLDER*.csv); do
    NAME=$(basename $DATA_FILE)
    # for n in 1 2 3 4 5 6 7 8 9 10; do
        # OUT_DIR="results/selected_mse/$n/"
    echo "NAME: $NAME" "DATA_FILE: $DATA_FILE" "OUT_DIR: $OUT_DIR" "n: $n"
    ./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE" -o "$OUT_DIR/static/" -n "$NAME" -w 0 -s 0
    ./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE" -o "$OUT_DIR/dynamic/" -n "$NAME" -w 0 -s 24
    # done
done

# DATA_FILE_="./data/original/20m.csv"
# NAME="20m.csv"
# for n in 0 1 2 3 4 6 12 ; do
#     OUT_DIR="results/20m_split/"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 1 "$n"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "$n"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "$n" 0
# done
# ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 168 "1" "peak"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "peak"
#     ./run_all_models.sh "config_files/config.yaml" "$DATA_FILE_" 0.2 "$OUT_DIR" "$NAME" 0 1 "peak" 0

