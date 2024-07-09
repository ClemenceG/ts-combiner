# from multiple_experiments import Combined_Experiment
# from experiment import Experiment
from data.utils import read_config, read_raw_data_csv, split_train_test, split_target
from models import get_model, get_tuning_params
import pandas as pd
import numpy as np
import sys
import sklearn
import importlib
import os
from sklearn.model_selection import GridSearchCV


def load_data_and_config(config_file, data_file=''):
    out_fp = ''
    if not(data_file == ''):
        print(f'Data file provided: {data_file}')   
        print(f'Config file provided: {config_file}')    
        config = read_config(config_file)
        config['data']['train_file'] = data_file
    elif config_file == '':
        print("Specify accessible data file")
        print(f'{sys.argv[1]} not found')
        sys.exit(1)
    else:
        print(f'Config file provided: {config_file}')    
        config = read_config(config_file)
    
    # if out_fp != '': config['output_path'] = out_fp

    
    drop_cols = config['drop_columns'].append('Unnamed: 6') if 'drop_columns' in config.keys() else ['Unnamed: 6']
    print(drop_cols)

    train_file = config['data']['train_file']

    if 'test_file' in config.keys():
        train_df = read_raw_data_csv(train_file, drop_cols=drop_cols), 
        test_df = read_raw_data_csv(config['data']['test_file'], drop_cols=drop_cols)
        df = pd.concat([train_df, test_df], axis=1)
        train_ratio = train_df.shape[0] / df.shape[0]
    else:
        df = read_raw_data_csv(train_file, drop_cols=drop_cols)

        train_ratio =  float(config['train_ratio']) if 'train_ratio' in config.keys() else 0.8
        assert train_ratio <= 1 and train_ratio >= 0, "Train Ratio must be between 0,1"
        print(f'Splitting {data_file} into train/test data with train ratio {train_ratio}') 
        # train_ratio = float(config['train_ratio'])
        config['train_ratio'] = train_ratio

        
    config['split_str'] = config['test_file'] if 'test_file' in config['data'].keys() else str(config['train_ratio'])

    print(df.head())
    print(f'Train Ratio: {train_ratio}')

    return df, config, train_ratio

def get_data_splits(df, config):
    if 'split_day' in config.keys():
        if isinstance(config['split_day'], int) and config['split_day'] > 0:
            print('Splitting data into', config['split_day'], 'groups')
            group_hr = df.index.hour.astype(int) // int(config['split_day'])
            dfs = [df[group_hr == i] for i in range(int(24/int(config['split_day'])))]

        elif config['split_day'] == 'peak':
            print('Splitting data into peak hours')
            peaks = [[6, 7, 8, 9], [10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], [22, 23, 0, 1, 2, 3, 4, 5]]
            hour_idx = df.index.hour.astype(int)
            dfs = [df[hour_idx.isin(peak)] for peak in peaks]

        else: 
            print('Invalid split_day value. Splitting data into one group')
            dfs = [df]

        print('Unique hours in each group', df.index.hour.value_counts())
        # for i, df in enumerate(dfs): print(f'DF {i} shape : {df.shape}')
    else:
        dfs = [df]
        
    return dfs

def run_train_test(model, X, y, step, train_window, end_train):
    n = X.shape[0]

    tot_iters = int((n-end_train)/step) + 1
    tot_preds = n-end_train
    if end_train == n:
        tot_iters = 1
        tot_preds = n
        

    coefs = np.zeros((tot_iters, X.shape[1]+1))
    results = np.zeros((tot_preds))
    coef_dates = []

    for cntr in range(end_train, n+1, step):
        # Train Model
        X_train, y_train = X.iloc[max((cntr+1 -train_window), 0):cntr,:], y.iloc[max((cntr+1 - train_window),0):cntr]
        model.fit(X_train, y_train)

        # Predict
        if end_train == n:
            X_test = X
            preds = model.predict(X_test)
            results = preds
        else:
            pred_cntr = cntr + step if cntr + step + 1 <= n else n+1
            X_test = X.iloc[cntr:pred_cntr,:]
            preds = model.predict(X_test)
            results[cntr-end_train:pred_cntr-end_train] = preds

        # Save Coefficients
        idx = ((cntr-end_train)//step) 
        coefs[idx, :len(model.coef_)] = model.coef_
        if hasattr(model, 'intercept_'):
            coefs[idx, -1] = model.intercept_
        else:
            coefs[idx, -1] = 0
        if len(coef_dates) != coefs.shape[0]:
            coef_dates.append(X_train.index[-1])

    return results, coefs, coef_dates


def store_coefs_results(coefs, results, config, coef_dates, results_dates, df, i):

    cols = list(df.columns)
    cols.remove(config.get('target', 'BQ'))
    # Store Results and Coefficients

    new_folder = config['name']+"_"+config['split_str']+"_"+str(config['train_window'])+"_"+str(config['step'])+"_"+str(config['split_day'])+"/"
    path = os.path.join(config['output_path'], new_folder)
    
    if not os.path.exists(path):
        os.makedirs(path)
        print('Making new folder:', path)

    cols = list(cols)
    cols.append('intercept')
    print('-'*50, '\n', '-'*50, '\n', f'Columns: {cols}')   
    # Store Coefficients for each model
    for k in config['models']:
        k = list(k.keys())[0] if type(k) == dict else k

        coefs_df = pd.DataFrame(coefs[k], columns=cols)
        coefs_df['date'] = coef_dates
        coefs_df.to_csv(f'{path}{i}_{k}_coefs.csv', index=False)
        
        print('-'*50, '\n', f'Coefs stored for: {k}, {coefs_df.shape}')
        print(coefs_df.head())
        print(f'{k} coefs saved to {path}{i}_{k}_coefs.csv')
    
    # Store Results
    res_df = pd.DataFrame.from_dict(results)
    res_df['date'] = results_dates
    res_df.set_index('date', inplace=True)
    res_df = pd.concat([df.iloc[-res_df.shape[0]:, :], res_df], axis=1)
    print(res_df.head())
    res_df.to_csv(f'{path}{i}_python_results.csv') 
    print(f'Results saved to {path}{i}_python_results.csv')

def get_model_attrbs(name, X, y, config):
    if type(name) == str:
        model_name = name
        params = {}
        run_name = name
    elif type(name) == dict:
        run_name = list(name.keys())[0]
        model_name = name[run_name]['name']
        params = name[run_name]['params']
    else:
        raise ValueError('Model name must be a string or a dictionary')
        exit(1)

    if config.get('tune', False):
        params = tune_model(model_name, params, X, y, config)

    model_class = get_model(model_name)
    return run_name, model_class, params

def run_models(i, df, config, train_ratio):
    n, _ = df.shape
    end_train = int(df.shape[0] * train_ratio)

    print(f'Running for {n} rows\nEnd Train: {end_train}')
    step =  n - end_train + 1  if config["step"] <= 0 else config["step"]	
    train_window = train_window = df.shape[0] if config["train_window"] <= 0 else config["train_window"]

    ### Data Prep for Training
    target= config['target'] if 'target' in config.keys() else 'BQ'
    X, y = split_target(df, target=target)  

    print(f'X shape: {X.shape}, y shape: {y.shape}')

    coefs, results = {}, {}
    coef_dates = []

    # Run MODELS
    for name in config['models']:
        print(f'Running model {name}...')
        run_name, model_class, params = get_model_attrbs(name, X, y, config)
        model = model_class(**params)

        if config.get('run', True):
            results[run_name], coefs[run_name], coef_dates = run_train_test(model, X, y, step, train_window, end_train)
            print(f'{run_name} model done')
    results_dates = X.index[end_train:] if end_train != n else X.index
    
    if config.get('run', True):
        store_coefs_results(coefs, results, config, coef_dates, results_dates, df, i)

    
def store_tuning_results(grid_search, model_name, config):
    new_folder = config['name']+"_"+config['split_str']+"_"+str(config['train_window'])+"_"+str(config['step'])+"_"+str(config['split_day'])+"/"
    
    path = os.path.join(config['output_path'], new_folder)
    if not os.path.exists(path):
        os.makedirs(path)
        print('Making new folder:', path)

    path = os.path.join(path, 'tuning_results')
    if not os.path.exists(path):
        os.makedirs(path)
        print('Making new folder:', path)
    
    best_params_path = os.path.join(path, f"{model_name}_best_params.json")
    with open(best_params_path, 'w') as f:
        f.write(str(grid_search.best_params_))
    print(f"Best parameters for {model_name} saved to {best_params_path}")

    results_df = pd.DataFrame(grid_search.cv_results_)
    results_path = os.path.join(path, f"{model_name}_gridsearch_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"Grid search results for {model_name} saved to {results_path}")
    return

def tune_model(model_name, params, X, y, config):
    model_class = get_model(model_name)

    print(f"Tuning model {model_name}...")
    if params == {}:
        params = get_tuning_params(model_name)
    
    if params == {}:
        print(f"Skipping tuning for {model_name}")
        return {}

    grid_search = GridSearchCV(model_class(), params, cv=5, scoring='neg_mean_squared_error')
    grid_search.fit(X, y)
    print(f"Best parameters for {model_class}: {grid_search.best_params_}")
    store_tuning_results(grid_search, model_name, config)

    return grid_search.best_params_


if __name__ == '__main__':
    # python3 run_models flag config_file data_path train_ratio
    print("-"*50, "\n","-"*50, "Running models...", "-"*50, "\n")
    print(sys.argv)

    config_file = sys.argv[1]
    data_file = sys.argv[2]
    train_ratio = sys.argv[3]
    if len(sys.argv) < 2:
        print("Please provide a configuration file.")
        sys.exit(1)
    
    config_file = sys.argv[1]
    df, config, train_ratio_config = load_data_and_config(config_file)
    train_ratio = float(train_ratio) if train_ratio != '' else train_ratio_config
    config['train_ratio'] = train_ratio

    #### Get config parameters
    dfs = get_data_splits(df, config)
    for i, df in enumerate(dfs):
        print(f'Running for group {i}')
        run_models(i, df, config, train_ratio)

    