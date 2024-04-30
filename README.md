<<<<<<< HEAD
# Project README

## Repo Content
- `/archive`: Jerome's code
- `/config_files`: contains template yaml files for experiments
    - `/tuning`: contains template yaml files for tuning
- `/data`: contains template data
    - `/data/data_analysis.ipynb`: preliminary analysis of toy data
    <!-- - `raw_data.py`: dataset processing code -->
    <!-- - `utils.py`: data related util functions -->
- `/logs`: scores for tuning and experiment runs
- `/models`: coefficents and models (in joblib for sklearn, h5 for pytorch)
- `/src`: contains code for pipelines, data processing 
    <!-- - `src/pipeline_sklearn`: code for sklearn pipeline -->
    - `src/tuning.py`: python code for sklearn hyperparameter tuning
    - `src/experiment.py`: python code for sklearn training
    - `src/data`: code to process data
- `/notebooks`: 
    - `notebooks/coef_analysis.ipynb`: coeficient visualizations
    - `notebooks/data_analysis.ipynb`: data analysis
    - `notebooks/data_preprocessing.ipynb`: playground data preprocessing
    - `notebooks/ls_methods.ipynb`: least squares linear combinations - Julia
    - `notebooks/results_visualization.ipynb`: playground python and julia prediction visualizations (violon plots)
    - `notebooks/visual_multiple_models.ipynb`: visualization from prediction CSVs

## How to run the Sklearn-Pipeline
1. Pre-process data: cf. Data Format
2. Tune Model to obtain hyperparameters: cf. Running the Hyperparameter tuning Experiment
3. Train/Test Model: cf.Running the Final Experiment

## Data Format
```csv
date,BQ,model_1, model_2,...,model_n, col_to_drop_1, ...
202311030000,204324,34214,...,34214,abc, ...
202311030100,20543,34214,...,34214,abc, ...
202311030200,19432,34214,...,34214,abc, ...
```
__Note:__ Compatible date formats: %Y%m%d%H%M, %Y-%m-%d %H:%M or %Y-%m-%d %H:%M:%S
This is the standard format for the processed data. Columns to drop and target column name can be specified in the config file. `timestamp` column is automatically dropped.

### Steps to obtain clean the data:

Run shell script from command line:
```bash
./process_raw_data.sh /path/to/raw_data.csv [train_ratio]
```
`[train_ration]` is an optional argument to split data into a train and test set. Set to a float between 0 and 1, e.g. 0.8.

The data is stored in indicated file (for cleaning) or directory (for train/test split).

__Assumption__:
Models are iteratively trained, thus train/test split is done such that test data is from "after" the train data to avoid leakage.

<!-- ## Running the Hyperparameter TUNING Experiment:

__Configure YAML File__

The YAML file contains key configurations for the ML experiment, including model specifications, dataset paths, hyperparameters, and output settings. Here's a template for the YAML configuration:

```yaml
model_attributes:
  module: sklearn.linear_model
  name: LogisticRegression

hyperparameters:
  penalty:
    - l1
    - l2
  C:
    - 0.1
    - 1.0
    - 10.0

cross_validation:
  cv: 5
  scoring: neg_root_mean_squared_error
  valid_days: 7

metrics:
    - neg_mean_absolute_error
#     other: 
#     - r2
#- neg_root_mean_squared_error

dataset:
  train_path: data/train_data.csv  # Path to the dataset
  test_path: data/test_data.csv  # Path to the dataset
  target_column: BQ  # Name of the target variable column
  train_size: 0.9

# Preprocessing steps might include scaling for Ridge regression
preprocessing: null
#   - StandardScaler

# Execution settings
execution:
  n_jobs: 1  # Number of parallel jobs to run
  random_state: 42  # Seed for reproducibility
  verbose: 3  # Level of verbosity
  log: 1 # if > 1 stored to log

model_output:
  path: models/

score_output:
  path: logs/
```
Replace placeholder paths and parameters with those relevant to your experiment.


### Steps:

1. **Prepare your YAML configuration file** following the template provided above, ensuring it reflects your experiment's specifics.

3. **Run the tuning** by executing the Bash script with the YAML configuration file as an argument:

    ```bash
    ./run_tuning.sh /path/to/your/config.yaml
    ```

    Replace `/path/to/your/config.yaml` with the actual path to your YAML file.

The script will verify the existence of the specified YAML file and `tuning.py`, then proceed to run the tuning script with the provided configuration. Results, including the tuned model and performance scores, will be saved to the paths specified in the YAML file.

## Running the Final Experiment:
Obtain optimal hyperparameters from grid search cross-validation with metric provided in YAML config file.

The Bash script `run_tuning.sh` is used to execute the tuning process.

### Steps:

1. **Prepare your YAML configuration file** Edit the template provided above, such that the hyperparameter section only contains one value per hyperparameter:

```yaml
hyperparameters:
  penalty: l1
  C: 1.0
```
Verify that it reflects your experiment's specifics. -->

2. **Run the experiment** by executing the Bash script with the YAML configuration file as an argument:

    ```bash
    ./run_experiment.sh flag /path/to/your/config.yaml path/to/data train_ratio
    ```
    Replace `/path/to/your/config.yaml` with the actual path to your YAML file.
    Replace `flag` by 0 or 1: 0 if one model ran, 1 if multiple models ran.

    Example: 
    ```bash
    run_experiment.sh 1 config_files/multiple_models.yaml data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv .7
    ```
    or 
    ```bash
    run_experiment.sh 0 config_files/lin_reg.yaml data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv .7
    ```

The script will verify the existence of the specified YAML file and `experiment.py`, then proceed to run the tuning script with the provided configuration. Results, including the tuned model and performance scores, will be saved to the paths specified in the YAML file.



**Run Multiple Experiments**

With the following format for config file:
```yaml
name: exp_name

same_dataset: True

config_files:
- config_files/sklearn/ridge.yaml
- config_files/sklearn/lasso_not_scaled.yaml
- config_files/sklearn/lin_reg.yaml
# - config_files/sklearn/lasso_lag.yaml

execution:
  log: 1

model_output:
  path: models/final/  # Directory to save the final trained model

score_output:
  path: logs/final/  # Directory to save the final scores and metrics
```
The test predictions are stored in: `logs/final/exp_name.csv`.

## Julia Script

**Run Multiple Experiments**
by executing the Bash script with the YAML configuration file as an argument:

    ```bash
    ./run_experiment.sh flag /path/to/your/config.yaml path/to/data train_ratio
    ```
    Replace `/path/to/your/config.yaml` with the actual path to your YAML file.
    Replace `flag` by 0 or 1: 0 if one model ran, 1 if multiple models ran.

    Example: 
    ```bash
    run_julia.sh config_files/julia_configs/julia_multiple.yaml data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv .7
    ```
    or from folder: ```/src/src_julia/```
    ```bash
    julia Main.jl ../../config_files/julia_configs/julia_multiple.yaml ../../data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN_clean.csv .99
    ```

The script will verify the existence of the specified YAML file and `Main.jl`, then proceed to run the tuning script with the provided configuration. Results, including the tuned model and performance scores, will be saved to the paths specified in the YAML file.

## Potential Source of Error:
- Shell scripts need to be made executable
=======
# Electricity Demand Model Combination

Initial commit built on the work of Jerome Emery
>>>>>>> 19fc40e29f489789a9c6e1ce90fc6d61c7eefa38
