#!/bin/bash

# Check if a command-line argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 path/to/config.yaml"
    exit 1
fi

# The first command-line argument is the path to the YAML configuration file
JULIA_CONFIG_FILE="$1"
PYTHON_CONFIG_FILE="$2"
DATA_FILE="$3"
TRAIN_RATIO="$4"
OUTPUT_DIR="$5"
NAME="$6"
TRAIN_WINDOW="$7"
ADAP_UPDATE="$8"

echo "Running training for $DATA_FILE with train ratio $TRAIN_RATIO and output directory $OUTPUT_DIR"
echo "If Specified: Using $TRAIN_RATIO train ratio, $OUTPUT_DIR output directory, $TRAIN_WINDOW train window, $ADAP_UPDATE adaptive update"

JULIA_TRAINING_SCRIPT="src/src_julia/run_models.jl"
# Check if the training.py script exists
if [ -f "$JULIA_TRAINING_SCRIPT" ]; then
    echo "Found Training script: $JULIA_TRAINING_SCRIPT"
else
    echo "Tuning script not found at: $JULIA_TRAINING_SCRIPT"
    exit 1
fi
if [ -f "$JULIA_CONFIG_FILE" ]; then
    echo "Found configuration file: $JULIA_CONFIG_FILE"
else
    echo "Configuration file not found at: $JULIA_CONFIG_FILE"
    exit 1
fi
julia "$JULIA_TRAINING_SCRIPT" "$JULIA_CONFIG_FILE" "$DATA_FILE" "$TRAIN_RATIO" "$OUTPUT_DIR" "$NAME" "$TRAIN_WINDOW" "$ADAP_UPDATE"
# 

# Path to training.py script
PYTHON_TRAINING_SCRIPT="src/src_python/run_models.py"
if [ -f "$PYTHON_TRAINING_SCRIPT" ]; then
    echo "Found Training script: $PYTHON_TRAINING_SCRIPT"
else
    echo "Tuning script not found at: $PYTHON_TRAINING_SCRIPT"
    exit 1
fi
if [ -f "$PYTHON_CONFIG_FILE" ]; then
    echo "Found configuration file: $PYTHON_CONFIG_FILE"
else
    echo "Configuration file not found at: $PYTHON_CONFIG_FILE"
    exit 1
fi
python "$PYTHON_TRAINING_SCRIPT" "$PYTHON_CONFIG_FILE" "$DATA_FILE" "$TRAIN_RATIO" "$OUTPUT_DIR" "$NAME" "$TRAIN_WINDOW" "$ADAP_UPDATE"

if [ $? -eq 0 ]; then
    echo "Training completed successfully."
else
    echo "Training script encountered an error."
    exit 1
fi
# Path to visualizations script
# python src/src_python/generate_visualizations.py "$CONFIG_FILE_PYTHON" "$DATA_FILE_" "$TRAIN_RATIO" "$OUTPUT_DIR" "$NAME" "$TRAIN_WINDOW" "$ADAP_UPDATE"
