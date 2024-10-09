#!/bin/bash

# Check if a command-line argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 path/to/config.yaml"
    exit 1
fi

# The first command-line argument is the path to the YAML configuration file
CONFIG_FILE="$1"

shift
while [ $# -gt 0 ]; do
  case $1 in
    -f | --file)
        # if [["$2" == -*]]; then
        #     echo "File not specified." 
        #     exit 1
        # fi
        DATA_FILE=$2
        shift
        ;;
    -r | --ratio)
        TRAIN_RATIO=$2
        shift
    ;;
    -o | --output)
        OUTPUT_DIR=$2
        shift
    ;;
    -n | --name)
        NAME=$2
        shift
    ;;
    -w | --window)
        TRAIN_WINDOW=$2
        shift

    ;;
    -a | --adaptive)
        ADAP_UPDATE=$2
        shift
    ;;
    -t | --split)
        SPLIT_DAYS=$2
        shift
    ;;
    -s | --step)
        STEP=$2
        shift
    ;;
  esac
  shift
done
echo "DATA_FILE: $DATA_FILE" "TRAIN_RATIO: $TRAIN_RATIO"          
echo "OUTPUT_DIR: $OUTPUT_DIR" "NAME: $NAME" "TRAIN_WINDOW: $TRAIN_WINDOW" "ADAP_UPDATE: $ADAP_UPDATE" "SPLIT_DAYS: $SPLIT_DAYS" "STEP: $STEP"

# DATA_FILE="$2"
# TRAIN_RATIO="$3"
# OUTPUT_DIR="$4"
# NAME="$5"
# TRAIN_WINDOW="$6"
# ADAP_UPDATE="$7"
# SPLIT_DAYS="$8"
# STEP="$9"

echo "Running training for $DATA_FILE with train ratio $TRAIN_RATIO and output directory $OUTPUT_DIR"
echo "If Specified: Using $TRAIN_RATIO train ratio, $OUTPUT_DIR output directory, $TRAIN_WINDOW train window, $ADAP_UPDATE adaptive update"
echo "If Specified: Using $SPLIT_DAYS split days, $STEP step"

JULIA_TRAINING_SCRIPT="src/src_julia/run_models.jl"
# Check if the training.py script exists
if [ -f "$JULIA_TRAINING_SCRIPT" ]; then
    echo "Found Training script: $JULIA_TRAINING_SCRIPT"
else
    echo "Tuning script not found at: $JULIA_TRAINING_SCRIPT"
    exit 1
fi
if [ -f "$CONFIG_FILE" ]; then
    echo "Found configuration file: $CONFIG_FILE"
else
    echo "Configuration file not found at: $CONFIG_FILE"
    exit 1
fi
julia "$JULIA_TRAINING_SCRIPT" "$CONFIG_FILE" -f "$DATA_FILE" -r "$TRAIN_RATIO" -o "$OUTPUT_DIR" -n "$NAME" -w "$TRAIN_WINDOW" -a "$ADAP_UPDATE" -s "$SPLIT_DAYS" -t "$STEP"
# "$DATA_FILE" "$TRAIN_RATIO" "$OUTPUT_DIR" "$NAME" "$TRAIN_WINDOW" "$ADAP_UPDATE" "$SPLIT_DAYS" "$STEP"
# 

# Path to training.py script
PYTHON_TRAINING_SCRIPT="src/src_python/run_models.py"
if [ -f "$PYTHON_TRAINING_SCRIPT" ]; then
    echo "Found Training script: $PYTHON_TRAINING_SCRIPT"
else
    echo "Tuning script not found at: $PYTHON_TRAINING_SCRIPT"
    exit 1
fi
if [ -f "$CONFIG_FILE" ]; then
    echo "Found configuration file: $CONFIG_FILE"
else
    echo "Configuration file not found at: $CONFIG_FILE"
    exit 1
fi
python "$PYTHON_TRAINING_SCRIPT" "$CONFIG_FILE" -f "$DATA_FILE" -r "$TRAIN_RATIO" -o "$OUTPUT_DIR" -n "$NAME" -w "$TRAIN_WINDOW" -a "$ADAP_UPDATE" -s "$SPLIT_DAYS" -t "$STEP"
# python "$PYTHON_TRAINING_SCRIPT" "$CONFIG_FILE" "$DATA_FILE" "$TRAIN_RATIO" "$OUTPUT_DIR" "$NAME" "$TRAIN_WINDOW" "$ADAP_UPDATE" "$SPLIT_DAYS" "$STEP"

if [ $? -eq 0 ]; then
    echo "Training completed successfully."
else
    echo "Training script encountered an error."
    exit 1
fi
