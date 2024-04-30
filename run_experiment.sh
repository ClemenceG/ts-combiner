#!/bin/bash

# Check if a command-line argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 path/to/config.yaml"
    exit 1
fi

# The first command-line argument is the path to the YAML configuration file
MULTIPLE_FLAG="$1"
CONFIG_FILE="$2"
DATA_FILE="$3"
TRAIN_RATIO="$4"

TRAINING_SCRIPT="src/src_python/run_models.py"
# Check if the tuning.py script exists
if [ -f "$TRAINING_SCRIPT" ]; then
    echo "Found Training script: $TRAINING_SCRIPT"
else
    echo "Tuning script not found at: $TRAINING_SCRIPT"
    exit 1
fi


# Check if the YAML configuration file exists
if [ -f "$CONFIG_FILE" ]; then
    echo "Found configuration file: $CONFIG_FILE"
else
    echo "Configuration file not found at: $CONFIG_FILE"
    exit 1
fi


# # Split the data, train/test
echo "Splitting data at: $DATA_FILE at $TRAIN_RATIO"
echo "Cleaning data, potentially cleaning..."
python3 "$TRAINING_SCRIPT" "$MULTIPLE_FLAG" "$CONFIG_FILE" "$DATA_FILE" "$TRAIN_RATIO"

# Path to the tuning.py script
# # TRAINING_SCRIPT="src/pipeline_sklearn/experiment.py"
# DATA_PARSE_SCRIPT="src/data/raw_data.py"
# TRAINING_SCRIPT="src/multiple_experiments.py"


# # Check if the tuning.py script exists
# if [ -f "$TRAINING_SCRIPT" ]; then
#     echo "Found Training script: $TRAINING_SCRIPT"
# else
#     echo "Tuning script not found at: $TRAINING_SCRIPT"
#     exit 1
# fi


# # Split the data, train/test
# echo "Splitting data at: $DATA_FILE at $TRAIN_RATIO"
# echo "Cleaning data, potentially cleaning..."
# python3 "$PROCESS_FILE" "$DATA_FILE" "$TRAIN_RATIO"

# # Run the tuning.py script with the YAML configuration file
# echo "Running Training script with configuration..."
# python3 "$TRAINING_SCRIPT" "$CONFIG_FILE" 

# Check if the tuning script ran successfully
if [ $? -eq 0 ]; then
    echo "Training completed successfully."
else
    echo "Training script encountered an error."
    exit 1
fi
