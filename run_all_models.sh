#!/bin/bash

# Check if a command-line argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 path/to/config.yaml"
    exit 1
fi

# The first command-line argument is the path to the YAML configuration file
CONFIG_FILE_JULIA="$1"
CONFIG_FILE_PYTHON="$2"
DATA_FILE_="$3"
TRAIN_RATIO="$4"


./run_exps_julia.sh $CONFIG_FILE_JULIA $DATA_FILE_ $TRAIN_RATIO
./run_exps_python.sh $CONFIG_FILE_PYTHON $DATA_FILE_ $TRAIN_RATIO

####### JULIA #######
# TRAINING_SCRIPT_JULIA="src/src_julia/Main.jl"
# if [ -f "$TRAINING_SCRIPT_JULIA" ]; then
#     echo "Found Training script: $TRAINING_SCRIPT_JULIA"
# else
#     echo "Tuning script not found at: $TRAINING_SCRIPT_JULIA"
#     exit 1
# fi
# # Check if the YAML configuration file exists
# if [ -f "$CONFIG_FILE_JULIA" ]; then
#     echo "Found configuration file: $CONFIG_FILE_JULIA"
# else
#     echo "Configuration file not found at: $CONFIG_FILE_JULIA"
#     exit 1
# fi
# # # Split the data, train/test
# echo "Splitting data at: $DATA_FILE at $TRAIN_RATIO"
# echo "Cleaning data, potentially cleaning..."
# julia "$TRAINING_SCRIPT_JULIA" "$CONFIG_FILE_JULIA" "$DATA_FILE" "$TRAIN_RATIO"
# if [ $? -eq 0 ]; then
#     echo "Training completed successfully."
# else
#     echo "Training script encountered an error."
#     exit 1
# fi
# ./run_exps_julia.sh $CONFIG_FILE_JULIA $DATA_FILE_ $TRAIN_RATIO
# ./run_exps_python.sh $CONFIG_FILE_PYTHON $DATA_FILE_ $TRAIN_RATIO
####### PYTHON #######
# TRAINING_SCRIPT_PYTHON="src/src_python/run_models.py"
# if [ -f "$TRAINING_SCRIPT_PYTHON" ]; then
#     echo "Found Training script: $TRAINING_SCRIPT_PYTHON"
# else
#     echo "Tuning script not found at: $TRAINING_SCRIPT_PYTHON"
#     exit 1
# fi
# # Check if the YAML configuration file exists
# if [ -f "$CONFIG_FILE_PYTHON" ]; then
#     echo "Found configuration file: $CONFIG_FILE_PYTHON"
# else
#     echo "Configuration file not found at: $CONFIG_FILE_PYTHON"
#     exit 1
# fi
# # # Split the data, train/test
# echo "Splitting data at: $DATA_FILE at $TRAIN_RATIO"
# echo "Cleaning data, potentially cleaning..."
# python "$TRAINING_SCRIPT_PYTHON" "$CONFIG_FILE_PYTHON" "$DATA_FILE" "$TRAIN_RATIO"
# if [ $? -eq 0 ]; then
#     echo "Training completed successfully."
# else
#     echo "Training script encountered an error."
#     exit 1
# fi

