#!/bin/bash

# Check if a command-line argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 path/to/config.yaml"
    exit 1
fi

# The first command-line argument is the path to the YAML configuration file
CONFIG_FILE="$1"
DATA_FILE="$2"
RATIO="$3"

# Path to the tuning.py script
# TUNING_SCRIPT="src/pipeline_sklearn/tuning.py"
TUNING_SCRIPT="src/src_python/tuning.py"

# Check if the YAML configuration file exists
if [ -f "$CONFIG_FILE" ]; then
    echo "Found configuration file: $CONFIG_FILE"
else
    echo "Configuration file not found at: $CONFIG_FILE"
    exit 1
fi

# Check if the tuning.py script exists
if [ -f "$TUNING_SCRIPT" ]; then
    echo "Found tuning script: $TUNING_SCRIPT"
else
    echo "Tuning script not found at: $TUNING_SCRIPT"
    exit 1
fi

# Run the tuning.py script with the YAML configuration file
echo "Running tuning script with configuration..."
python "$TUNING_SCRIPT" "$CONFIG_FILE" "$DATA_FILE" "$RATIO"

# Check if the tuning script ran successfully
if [ $? -eq 0 ]; then
    echo "Tuning completed successfully."
else
    echo "Tuning script encountered an error."
    exit 1
fi
