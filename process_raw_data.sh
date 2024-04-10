#!/bin/bash

# Check if a command-line argument is provided
if [ $# -eq 0 ]; then
    echo "Specify file to split"
    exit 1
fi

# The first command-line argument is the path to the YAML configuration file
DATA_FILE="$1"
TRAIN_RATIO="$2"

# Path to the split_train_test python code
PROCESS_FILE="src/data/raw_data.py"

# Check if the Data file exists
if [ -f "$DATA_FILE" ]; then
    echo "Found data file: $DATA_FILE"
else
    echo "Data file not found at: $DATA_FILE"
    exit 1
fi

# Check if the tuning.py script exists
if [ -f "$PROCESS_FILE" ]; then
    echo "Found Cleaning script: $PROCESS_FILE"
else
    echo "Cleaning script not found at: $PROCESS_FILE"
    exit 1
fi

# Run the tuning.py script with the YAML configuration file
echo "Cleaning data, potentially cleaning..."
python3 "$PROCESS_FILE" "$DATA_FILE" "$TRAIN_RATIO"

# Check if the tuning script ran successfully
if [ $? -eq 0 ]; then
    echo "Cleaning completed successfully."
else
    echo "Cleaning script encountered an error."
    exit 1
fi
