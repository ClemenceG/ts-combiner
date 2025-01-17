# Project README

## Installation
Run the following commands:
```
  pip3 install -r requirements.txt
  julia packages.jl
  chmod +x run_all_models.sh run_all_exps.sh generate_analysis.sh
```
Replace "julia" by the local command name for julia (e.g. "julia101") in the above line and on line 78 of the file `run_all_models.sh`.
Ran with julia 1.11.2 and python 3.9.10.

## Repo Content
- `run_all_models.sh` : Shell script to run both julia and python code with specified configuration files and parameters
- `run_all_exps.sh` : Bash file with template command line calls
<!-- - `generate_combination_analysis.sh` : Generates PDF and HTML files with analysis of predictions from CSV Files -->
- `generate_analysis.sh` : Generate plots and html for input files <!-- CORRECT -->
- `generate_combination_analysis.sh`: Generate plots and html for input files 
- `/config_files`: contains template yaml file
- `/data`: contains input csv files
- `/results`: Example Outputs (coded as `/idx_modelname_trainratio_trainwindow_step_daysplit/`)
- `/src`: contains code for pipelines, data processing
    - `run_models.py`: running models (called by run_all_models.sh)
    - `run_models.jl`: running models (called by run_all_models.sh)
    - `combination_analysis.py`: generate output analysis (called by generate_combination_analysis.sh)
    - `generate_analysis.py`: generate predictions analysis (called by generate_input_analysis.sh) outputs html, pdf 
    - `src/src_python`
      - `src_python/data_utils.py`: code to process input data and config files
      - `src_python/res_utlis.py`: code to process and format results, generate visualizations
      - `src_python/models/`: python models
    - `src/src_julia`
      - `src_julia/data_utils.jl`: code to process input data and config files
      - `src_julia/res_utlis.jl`: code to process and format results, generate visualizations
      - `src_julia/models.jl`: julia models
- `/notebooks` - Python: 
    - `notebooks/0_data_analysis.ipynb`: data analysis
    - `notebooks/0_synthetic_data.ipynb`: generate synthetic csv files to test models
    <!-- - `notebooks/1_julia_models.ipynb: playground for julia model - Julia -->
    <!-- - `notebooks/1_python_models.ipynb`: playground for python model - Python -->
    - `notebooks/1_qlearning_algo.ipynb`: Q Learning Algorithm for Dynamic Best Model Selection
    - `notebooks/2_compare_multiple_expirements.ipynb`: Compare In-Sample or Out-Of-Sample Prediction Performances between Different Experiments
    - `notebooks/2_visualize_coefficients.ipynb`: coeficient visualizations
    - `notebooks/2_visualize_one_experiment.ipynb`: Compare different combination models for one experiment
    - `notebooks/3_sanity_checks.ipynb`: Playground for different sanity checks
    <!-- - `notebooks/2_compare_window_frames.ipynb`: compare dynamic models, considering different train window sizes - Python -->
    <!-- - `notebooks/2_compare_model_count.ipynb`: compare dynamic models, considering different number model inputs - Python -->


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
<!-- 
        'train_file': ('f', 'Path to data file'),
        'train_ratio': ('r', 'Training ratio'),
        'out_dir': ('o', 'Output directory'),
        'name': ('n', 'Name of the experiment'),
        'train_window': ('w', 'Training window'),
        'adap_update': ('a', 'Adaptive update'),
        'split_day': ('t', 'Split day'),
        'step': ('s', 'Step'), -->
    ```
    ./run_all_models.sh /path/to/config.yaml [-fronwats]
    ```
    Replace `/path/to/config.yaml` with the actual path to your YAML file.

  Options
  **-f**  Path to input train data
  **-r** Train Ratio
  **-o** Output directory
  **-n**  Name of experiment
  **-w**  Training window size
  **-a**  Adaptive update coefficient (defaut: 1)
  **-t**  Type of or number of divisions in a day
  **-s**  Size of step forward, i.e. time between two estimations

    Example: 
    ```
    ./run_all_models.sh config_files/conig.yaml
    ```
    Can overwrite YAML information (except models)
    ```
    ./run_all_models.sh "config_files/config.yaml" -f "DATA_FILE" -r "TRAIN_RATIO" -o "OUT_DIR" -n "$NAME" -w 168 -a 0.8 -t "peak"-s 24
    ```

The script will verify the existence of the specified YAML files and training code. Predictions for test set and coefficients will be saved to the paths specified in the YAML file.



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


__step__ = {-1, n} : le pas d'avancé entre 2 réentrainement (et durée de prévision avec les mêmes coefficients), sans réentrainement. 
- step: -1: les coéfficients de pondérations sont statiques; i.e. toutes prévisions sont faites avec les mêmes coéfficients
- step: 1: les coéfficients de pondérations sont recalculés pour chaque pas de temps $t$ 
- step: n: les coefficients de pondérations sont recalculés à chaque $n$ pas

__train_window__ = {-1, n} : nombre de pas dans la fênetre d'entrainement
- train_window: -1 : $T_0$ entrainement est la première valeur du fichier (si step $\neq$ -1: fenêtre croissante d'entrainement)
- train_window: n : $T_1 - T_0 = n$ (si step $\neq$ -1: fenêtre glissante d'entrainement)

__split_day__ = {peak, -1, n} : division de la journée, en tranche de $n$ pas. Pour garantir que le réentrainement se fait toujours à la même heure, n doit être un diviseur de 24. Entrainement se fait sur les mêmes tranches.
- peak :  [[6, 7, 8, 9], [10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], [22, 23, 0, 1, 2, 3, 4, 5]]

__adap_update__ = \[0,1\] coefficient stabilisation parameter

## Input Analysis

Call the following to obtain a pdf with multiple graphs and html with errors and metrics for the predictions within the specified range of the ratio
```
 ./generate_analysis.sh IN_FILE OUT_DIR TARGET RATIO
```

## Output Format

All the output subdirectories will be stored in the folder specified in the config file, in a subfile of the following name: `filename_trainratio_trainwindow_step_daysplit`.
The predictions and coefficients are stored in the following manner:
- `in-sample predictions/`: in sample predictions (predictions done for smallest between the step and the prediction window)
- `coefs/`: coefficients
- `out-of-sample predictions/`: out-sample-predictions (predictions until the next step)
- `last insample/`: last training window of in-sample predictions for dynamic estimation

## Output Analysis
Initial Analysis with a PDF plots and the possibility of specifying the percentage analysed.
```
./generate_analysis.sh "./results/3m_0.2_0_24_0" "results/generate_analysis/combined/" "BQ" 0.7
```

Analysis of multiple experiments:
```
python src/comb_analysis.py "results/window_testing/20m" -m -p "train_window"
```
-m: multiple tag
-p: tag for the hyperparameter compared (None, train_window, step, adap, split_day, nb_models)
-t: target
-o: output

or one experiment:
```
python src/comb_analysis.py "$RES_DIR" -o "results/3m_results_analysis" -t "BQ"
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

