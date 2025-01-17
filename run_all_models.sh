#!/bin/bash

# Check if a command-line argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 path/to/config.yaml"
    exit 1
fi


CONFIG_FILE="$1"
shift
if [ -f "$CONFIG_FILE" ]; then
    echo ""
else
    echo "Configuration file not found at: $CONFIG_FILE"
    exit 1
fi

while [ $# -gt 0 ]; do
  case $1 in
    -f | --file)
        # if [["$2" == -*]]; then
        #     echo "File not specified." 
        #     exit 1
        # fi
        DATA_FILE=$2
        echo "Data file: $DATA_FILE"
        shift
        ;;
    -r | --ratio)
        TRAIN_RATIO=$2
        echo "Train ratio: $TRAIN_RATIO"
        shift
    ;;
    -o | --output)
        OUTPUT_DIR=$2
        echo "Output directory: $OUTPUT_DIR"
        shift
    ;;
    -n | --name)
        NAME=$2
        echo "Name: $NAME"
        shift
    ;;
    -w | --window)
        TRAIN_WINDOW=$2
        echo "Train window: $TRAIN_WINDOW"
        shift

    ;;
    -a | --adaptive)
        ADAP_UPDATE=$2
        echo "Adaptive update: $ADAP_UPDATE"
        shift
    ;;
    -t | --split)
        SPLIT_DAYS=$2
        echo "Split days: $SPLIT_DAYS"
        shift
    ;;
    -s | --step)
        STEP=$2
        echo "Step: $STEP"
        shift
    ;;
  esac
  shift
done


JULIA_TRAINING_SCRIPT="src/run_models.jl"
if [ -f "$JULIA_TRAINING_SCRIPT" ]; then
    echo "Running Julia Models"
else
    echo "Training script not found at: $JULIA_TRAINING_SCRIPT"
    exit 1
fi
julia "$JULIA_TRAINING_SCRIPT" "$CONFIG_FILE" -f "$DATA_FILE" -r "$TRAIN_RATIO" -o "$OUTPUT_DIR" -n "$NAME" -w "$TRAIN_WINDOW" -a "$ADAP_UPDATE" -t "$SPLIT_DAYS" -s "$STEP"


# Path to training.py script
PYTHON_TRAINING_SCRIPT="src/run_models.py"
if [ -f "$PYTHON_TRAINING_SCRIPT" ]; then
    echo "Running Python Script"
else
    echo "Training script not found at: $PYTHON_TRAINING_SCRIPT"
    exit 1
fi
python "$PYTHON_TRAINING_SCRIPT" "$CONFIG_FILE" -f "$DATA_FILE" -r "$TRAIN_RATIO" -o "$OUTPUT_DIR" -n "$NAME" -w "$TRAIN_WINDOW" -a "$ADAP_UPDATE" -t "$SPLIT_DAYS" -s "$STEP"

if [ $? -eq 0 ]; then
    echo "Training completed successfully."
else
    echo "Training script encountered an error."
    exit 1
fi
