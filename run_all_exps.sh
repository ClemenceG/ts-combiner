
#!/bin/bash

##################### DATA ANALYSIS ####################
# ./generate_input_analysis.sh "./data/original/3m.csv" "results/analysis" "BQ" 0.7


##################### RESULT ANALYSIS #####################
RES_DIR="results/3m_0.4_0_24_-1"
# ./generate_combination_analysis.sh "$RES_DIR"


##################### RUN ALL MODELS ####################
DATA_FILE_="./data/original/3m.csv"
NAME="3m.csv"
OUT_DIR="results/"
# ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.4 "$OUT_DIR" "$NAME" 0 "1"
# 
# ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml"

DATA_FILE_="./data/selected_mse/3m.csv"

# for n in a b c d e f i j k l ; do
for DATA_FILE_ in $(ls ./data/selected_mse/*.csv); do
    OUT_DIR="results/selected_mse/"
    NAME=$(basename "./data/selected_mse/$DATA_FILE_")
    echo $DATA_FILE_
    echo $NAME
    ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "$DATA_FILE_" 0.08 "$OUT_DIR" "$NAME" 168 "1"
done
# done
