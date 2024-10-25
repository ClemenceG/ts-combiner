#!/bin/bash
########################################## DEMO #########################################

##################### DATA ANALYSIS ####################
# ./generate_analysis.sh "./data/original/3m.csv" "results/generate_analysis/3m/" "BQ" 0.7


##################### RESULT ANALYSIS #####################
RES_DIR="results/static_run/3m_0.2_24_0_0" 
# ./generate_analysis.sh "$RES_DIR" "results/generate_analysis/3m_results/" "BQ" 0.7


##################### RUN ALL MODELS ####################
DATA_FILE="./data/original/3m.csv"
NAME="3m.csv"
OUT_DIR="results/static_run/"
./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE" -r 0.2 -o "$OUT_DIR" -n "$NAME" -s 0 -w 168 -a 1 -t 0

# # Config File Specifies for 20m
./run_all_models.sh "config_files/config.yaml"

# ########################################## DEMO PREP #########################################
# ./generate_analysis.sh "./data/original/20m.csv" "results/generate_analysis/20m/" "BQ" 0.7


# ##################### Different Windows ####################
DATA_FILE_="./data/original/3m.csv"
NAME="3m.csv"
OUT_DIR="results/window_testing/"
# for n in 0 24 168 ; do
#     ./run_all_models.sh "config_files/config.yaml" -f "$DATA_FILE_" -r 0.2 -o "$OUT_DIR" -n "$NAME" -s 24 -w "$n" -a 1 -t 12
# done

