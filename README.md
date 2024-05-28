# Project README

## Repo Content
- `run_all_models.sh` : Run both julia and python models with specified config files
- `run_exps_julia.sh` : Run julia models with specified config file
- `run_exps_python.sh` : Run python models with specified config file
- `run_tuning.sh` : Run tuning for python models with specified config file
- `/archive`: Jerome's code
- `/config_files`: contains template yaml files for experiments
- `/data`: contains csv files
- `/results`: coefficents and models (coded as `/idx_modelname_step_trainwindow_daysplit/`)
- `/src`: contains code for pipelines, data processing
    - `src/src_python`
      - `src_python/run_models.py`: running models (called by bash scripts)
      - `src_python/data`: code to process data and visualize (called by notebooks)
      - `src_python/models.py`: additionally implemented models
      - `src_python/tuning.py`: python code for sklearn hyperparameter tuning
      - `src_python/experiment.py`: model module for tuning.py 
    - `src/src_julia`
      - `src_julia/Main.jl` : running julia function (called by bash scripts)
      - `src_julia/Data.jl` : data processing module
      - `src_julia/MyModels.jl` : additionally implemented models
      - `src_julia/Utils.jl` : additional functions: error functions,....
- `/notebooks`: 
    - `notebooks/0_data_analysis.ipynb`: data analysis - Python
    - `notebooks/0_synthetic_data.ipynb`: generate synthetic csv files to test models  - Python
    - `notebooks/1_julia_models.ipynb`: playground for julia model - Julia
    - `notebooks/1_python_models.ipynb`: playground for python model - Python
    - `notebooks/2_results_visualization_static.ipynb`: playground python and julia prediction visualizations - Python
    - `notebooks/2_results_visualization_dynamic.ipynb`: playground for python and julia prediction visualizations for dynamic models - Python
    - `notebooks/2_coef_analysis.ipynb`: coeficient visualizations - Python


## Data Format
```csv
date,BQ,model_1, model_2,...,model_n, col_to_drop_1, ...
202311030000,204324,34214,...,34214,abc, ...
202311030100,20543,34214,...,34214,abc, ...
202311030200,19432,34214,...,34214,abc, ...
```
__Note:__ Compatible date formats: %Y%m%d%H%M, %Y-%m-%d %H:%M or %Y-%m-%d %H:%M:%S
This is the standard format for the processed data. Columns to drop and target column name can be specified in the config file. `timestamp` column is automatically dropped.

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
**Run Both Julia & Python Experiments** by executing the Bash script with the YAML configuration file as an argument:

    ```bash
    ./run_experiment.sh /path/to/your/config.yaml [path/to/data] [train_ratio]
    ```
    Replace `/path/to/your/config.yaml` with the actual path to your YAML file.

    Example: 
    ```bash
    ./run_experiment.sh config_files/multiple_models.yaml data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv .7
    ```

The script will verify the existence of the specified YAML file and `experiment.py`, then proceed to run the tuning script with the provided configuration. Results, including the tuned model and performance scores, will be saved to the paths specified in the YAML file.



**Run Python Experiments** by executing the Bash script with the YAML configuration file as an argument:

    ```bash
    ./run_experiment.sh /path/to/your/config.yaml [path/to/data] [train_ratio]
    ```
    Replace `/path/to/your/config.yaml` with the actual path to your YAML file.

    Example: 
    ```bash
    ./run_experiment.sh config_files/multiple_models.yaml
    ```
    or
    ```bash
    ./run_experiment.sh config_files/multiple_models.yaml data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv .7
    ```

The script will verify the existence of the specified YAML file and `experiment.py`, then proceed to run the tuning script with the provided configuration. Results, including the tuned model and performance scores, will be saved to the paths specified in the YAML file.

**Run Julia Experiments** by executing the Bash script with the YAML configuration file as an argument:
```bash
    ./run_experiment.sh /path/to/your/config.yaml [path/to/data] [train_ratio]
    ```
    Replace `/path/to/your/config.yaml` with the actual path to your YAML file.
    Replace `flag` by 0 or 1: 0 if one model ran, 1 if multiple models ran.

    Example: 
    ```bash
    ./run_julia.sh config_files/julia_configs/julia_multiple.yaml data/original/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv .7
    ```
    or
    ```bash
    ./run_julia.sh config_files/julia_configs/julia_multiple.yaml
    ```
    or from folder: ```/src/src_julia/```
    ```bash
    julia Main.jl ../../config_files/julia_configs/julia_multiple.yaml ../../data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN_clean.csv .99
    ```

The script will verify the existence of the specified YAML file and `Main.jl`, then proceed to run the tuning script with the provided configuration. Results, including the tuned model and performance scores, will be saved to the paths specified in the YAML file.


**YAML Format**

With the following format for config file:
```yaml
name: exp_name

data: ./data/original/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv

train_ratio: 0.7

models:
- lin_reg
- ./config_files/ridge.yaml
- ridge
- ./config_files/lasso.yaml
- simple_avg
- pcr

execution:
  log: 1

step: 0
train_window: 0

split_day: 0

output_path: ./results/  # Directory to save the final trained model
```
The test predictions are stored in: `./results/*filename*_*step*_*trainwindow*_*daysplit*/*idx*_*modelname*_results.csv`
The test coefficients are stored in: `./results/*filename*_*step*_*trainwindow*_*daysplit*/*idx*_*modelname*_coefs.csv`.


## Potential Source of Error:
- Shell scripts need to be made executable
=======
# Electricity Demand Model Combination

Initial commit built on the work of Jerome Emery


<!-- ### Steps to obtain clean the data:
Run shell script from command line:
```bash
./process_raw_data.sh /path/to/raw_data.csv [train_ratio]
```
`[train_ration]` is an optional argument to split data into a train and test set. Set to a float between 0 and 1, e.g. 0.8.

The data is stored in indicated file (for cleaning) or directory (for train/test split). -->

