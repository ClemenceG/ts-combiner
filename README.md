# Project README

## Repo Content
- `run_all_models.sh` : Run both julia and python models with specified config files
- `run_all_exps.sh` : Bash file for running other bash scripts
- `generate_combination_analysis.sh` : from results from run_all_models, generates coefficient plots
- `generate_input_analysis.sh` : Generate plots and html for input files
- `/config_files`: contains template yaml files for julia and python experiments
- `/data`: contains csv files
- `/results`: coefficents and models (coded as `/idx_modelname_trainratio_trainwindow_step_daysplit/`)
- `/src`: contains code for pipelines, data processing
    - `src/src_python`
      - `src_python/run_models.py`: running models (called by run_all_models.sh)
      - `src_python/data_utils.py`: code to process data and config files
      - `src_python/res_utlis.py`: code to process and results, generate visualizations
      - `src_python/models/`: python models
      - `src_python/input_analysis.py`: generate input analysis (called by generate_input_analysis.sh) -> generates html, pdf 
      - `src_python/combination_analysis.py`: generate output analysis (called by generate_combination_analysis.sh)
    - `src/src_julia`
      - `src_python/run_models.jl`: running models (called by run_all_models.sh)
      - `src_python/data_utils.jl`: code to process data and config files
      - `src_python/res_utlis.jl`: code to process and results, generate visualizations
      - `src_python/models.jl`: julia models
- `/notebooks`: 
    - `notebooks/0_data_analysis.ipynb`: data analysis - Python
    - `notebooks/0_synthetic_data.ipynb`: generate synthetic csv files to test models  - Python
    - `notebooks/1_julia_models.ipynb`: playground for julia model - Julia
    - `notebooks/1_python_models.ipynb`: playground for python model - Python
    - `notebooks/2_results_visualization_dynamic.ipynb`: playground for python and julia prediction visualizations for dynamic models - Python
    - `notebooks/2_compare_window_frames.ipynb`: compare dynamic models, considering different train window sizes - Python
    - `notebooks/2_compare_model_count.ipynb`: compare dynamic models, considering different number model inputs - Python
    - `notebooks/2_visualize_coefficients.ipynb`: coeficient visualizations - Python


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
    Can overwrite YAML information (except models)
    ```
    ./run_all_models.sh "config_files/julia_multiple.yaml" "config_files/python_multiple.yaml" "DATA_FILE" "TRAIN_RATIO" "OUT_DIR" "$NAME" "TRAIN_WINDOW_SIZE" "ADAPTIVE_PARAMETER"
    ```

The script will verify the existence of the specified YAML files and training code. predictions for test set and coefficients will, will be saved to the paths specified in the YAML file.



**YAML Format**

With the following format for config file:
```
name: 20m

data:
  train_file: ./data/original/20m/20m_train.csv
  test_file: ./data/original/20m/20m_test.csv

# target: "M1"
# drop_columns: ["M1"]

train_window: 168

# tune: True
run: True

adap_update: 1

step: 24

split_day: -1

models:
  - ENS_M1
  - EXPERIMENT_ENS_M2:
      name: ENS_M2
      params: 
        PARAM1: True
        PARAM2: N
      
output_path: ./results/  # Directory to save the final trained model
```
Data can also be given with a train ratio and only a train file:
```
name: 20m

data:
  train_file: ./data/original/20m/20m_train.csv
# target: "M1"
# drop_columns: ["M1"]

train_window: 168
train_ratio: 0.2

# tune: True
run: True

adap_update: 1

step: 24

split_day: -1

models:
output_path: ./results/  # Directory to save the final trained model
```

The test predictions for the example are stored in: `./results/filename_trainratio_trainwindow_step_daysplit/results/`
The test coefficients for the example are stored in: `./results/filename_trainratio_trainwindow_step_daysplit/coefs/`
The test error calculations for the example are stored in: `./results/filename_trainratio_trainwindow_step_daysplit/errors/`

__step__ = {-1, n} : le pas d'avancé entre 2 réentrainement (et durée de prévision avec les mêmes coefficients), sans réentrainement. 
- step: -1: les coéfficients de pondérations sont statiques; i.e. toutes prévisions sont faites avec les mêmes coéfficients
- step: 1: les coéfficients de pondérations sont recalculés pour chaque pas de temps $t$ 
- step: n: les coefficients de pondérations sont recalculés à chaque $n$ pas

__train_window__ = {-1, n} : nombre de pas dans la fênetre d'entrainement
- train_window: -1 : $T_0$ entrainement est la première valeur du fichier (si step $\neq$ -1: fenêtre croissante d'entrainement)
- train_window: n : $T_1 - T_0 = n$ (si step $\neq$ -1: fenêtre glissante d'entrainement)

__split_day__ = {peak, -1, n} : division de la journée, en tranche de $n$ pas. Pour garantir que le réentrainement se fait toujours à la même heure, n doit être un diviseur de 24. Entrainement se fait sur les mêmes tranches.
- split_day: peak :  [[6, 7, 8, 9], [10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], [22, 23, 0, 1, 2, 3, 4, 5]]

__adap_update__ = \[0,1\] coefficient stabilisation parameter

## Input Analysis

Call the following to obtain a pdf with multiple graphs and html with errors and metrics on train ratio
```
 ./generate_data_analysis.sh IN_FILE OUT_DIR TARGET TRAIN_RATIO
```


## Potential Source of Error:
- Shell scripts need to be made executable with the following command:
```
chmod +x the_script.sh
```


<!-- *Initial commit built on the work of Jerome Emery* -->


<!-- ### Steps to obtain clean the data:
Run shell script from command line:
```
./process_raw_data.sh /path/to/raw_data.csv [train_ratio]
```
`[train_ration]` is an optional argument to split data into a train and test set. Set to a float between 0 and 1, e.g. 0.8.

The data is stored in indicated file (for cleaning) or directory (for train/test split). -->

