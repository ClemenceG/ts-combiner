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


## Input Data Format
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


**Run Both Julia & Python Experiments** by executing the Bash script with the YAML configuration file as an argument:

    ```
    ./run_all_models.sh /path/to/julia/config.yaml /path/to/python/config.yaml 
    ```
    Replace `/path/to/your/config.yaml` with the actual path to your YAML file.

    Example: 
    ```
    ./run_all_models.sh config_files/julia_multiple.yaml config_files/python_multiple.yaml
    ```

The script will verify the existence of the specified YAML files and training code. predictions for test set and coefficients will, will be saved to the paths specified in the YAML file.



**Run Python Experiments** by executing the Bash script with the YAML configuration file as an argument:

    ```
    ./run_exps_python.sh /path/to/your/config.yaml [path/to/data] [train_ratio]
    ```
    Replace `/path/to/your/config.yaml` with the actual path to your YAML file.

    Example:
    ```
    ./run_exps_python.sh config_files/multiple_models.yaml
    ```
    or
    ```
    ./run_exps_python.sh config_files/python_multiple.yaml data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv .7
    ```

The script will verify the existence of the specified YAML files and training code. predictions for test set and coefficients will, will be saved to the paths specified in the YAML file.

**Run Julia Experiments** by executing the Bash script with the YAML configuration file as an argument:
```
  ./run_exps_julia.sh /path/to/your/config.yaml [path/to/data] [train_ratio]
  ```
  Replace `/path/to/your/config.yaml` with the actual path to your YAML file.
  Replace `flag` by 0 or 1: 0 if one model ran, 1 if multiple models ran.

  Example: 
  ```
  ./run_exps_julia.sh config_files/julia_multiple.yaml data/original/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv .7
  ```
  or
  ```
  ./run_exps_julia.sh config_files/julia_multiple.yaml
  ```
  or from folder: ```/src/src_julia/```
  ```
  julia Main.jl ../../config_files/julia_multiple.yaml ../../data/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN_clean.csv .99
  ```

The script will verify the existence of the specified YAML file and `Main.jl`, then proceed to run the tuning script with the provided configuration. Results, including the tuned model and performance scores, will be saved to the paths specified in the YAML file.


**YAML Format**

With the following format for config file:
```
name: exp_name

data: ./data/original/0_SIMULATIONS_RNP-BQ-TOP-DOWN-250_TCN.csv

train_ratio: 0.7

models:
- lin_reg
- lin_reg_intercept: 
  - name: lin_reg
  - params:
    - intercept: True
- ridge
- simple_avg
- pcr

execution:
  log: 1

step: -1
train_window: -1

split_day: 0

output_path: ./results/  # Directory to save the final trained model
```
The test predictions are stored in: `./results/*filename*_*trainratio*_*trainwindow*_*step*_*daysplit*/*idx*_[python/julia]_results.csv`
The test coefficients are stored in: `./results/*filename*_*trainratio*_*trainwindow*_*step*_*daysplit*/*idx*_*modelname*_coefs.csv`.

__step__ = {-1, n} : le pas d'avancé entre 2 réentrainement (et durée de prévision avec les mêmes coefficients), sans réentrainement. 
- step: -1: les coéfficients de pondérations sont statiques; i.e. toutes prévisions sont faites avec les mêmes coéfficients
- step: 1: les coéfficients de pondérations sont recalculés pour chaque pas de temps $t$ 
- step: n: les coefficients de pondérations sont recalculés à chaque $n$ pas

__train_window__ = {-1, n} : nombre de pas dans la fênetre d'entrainement
- train_window: -1 : $T_0$ entrainement est la première valeur du fichier (si step $\neq$ -1: fenêtre croissante d'entrainement)
- train_window: n : $T_1 - T_0 = n$ (si step $\neq$ -1: fenêtre glissante d'entrainement)

__split_day__ = {peak, -1, n} : division de la journée, en tranche de $n$ pas. Pour garantir que le réentrainement se fait toujours à la même heure, n doit être un diviseur de 24. Entrainement se fait sur les mêmes tranches.
- split_day: peak :  [[6, 7, 8, 9], [10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], [22, 23, 0, 1, 2, 3, 4, 5]]


## Potential Source of Error:
- Shell scripts need to be made executable


*Initial commit built on the work of Jerome Emery*


<!-- ### Steps to obtain clean the data:
Run shell script from command line:
```
./process_raw_data.sh /path/to/raw_data.csv [train_ratio]
```
`[train_ration]` is an optional argument to split data into a train and test set. Set to a float between 0 and 1, e.g. 0.8.

The data is stored in indicated file (for cleaning) or directory (for train/test split). -->

