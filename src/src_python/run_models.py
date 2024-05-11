# from multiple_experiments import Combined_Experiment
# from experiment import Experiment
from data.utils import read_config, read_raw_data_csv, split_train_test, split_target
import pandas as pd
import numpy as np
import sys
import sklearn
import importlib
import os

models = {
    "lin_reg": ("sklearn.linear_model","LinearRegression"),
    "lasso": ("sklearn.linear_model","Lasso"),
    "ridge": ("sklearn.linear_model","Ridge"),
    "simple_avg": ("models","SimpleAverage"),
}

if __name__ == '__main__':
    # python3 run_models flag config_file data_path train_ratio
    print("Running models...")
    print(sys.argv)
    if len(sys.argv) == 4:
        config_file = sys.argv[1]
        data_file = sys.argv[2]
        train_ratio = sys.argv[3]
        
        # Get config file
        print(f'Training Model using config file : {config_file}')
        config = read_config(config_file)
        print(data_file)
        df = read_raw_data_csv(data_file, drop_cols = ['Unnamed: 6'])
        if data_file[-4:] == '.csv':
            out_fp = data_file[:-4]


        if train_ratio == '':
            print(f'Train/Test ratio not provided, only cleaning')
            train_ratio = .8
        else:
            # assert float(train_ratio)
            train_ratio = float(train_ratio)
            assert train_ratio <= 1 and train_ratio >= 0, "Train Ratio must be between 0,1"
            print(f'Splitting {data_file} into train/test data with train ratio {train_ratio}') 
        end_train = int(df.shape[0] * train_ratio)
    
    elif len(sys.argv) == 2:   
        config_file = sys.argv[1]
        print("Training Model using config file :", config_file)
        config = read_config(config_file)
        train_file = config['data']['train_file']
        test_file = config['data']['test_file']

        data_dict = {"train": read_raw_data_csv(train_file, drop_cols = ['Unnamed: 6']), "test": read_raw_data_csv(test_file, drop_cols = ['Unnamed: 6'])}
        end_train = data_dict['train'].shape[0]

        df = pd.concat([data_dict['train'], data_dict['test']], axis=1)
    else:
        print("Specify accessible data file")
        print(f'{sys.argv[1]} not found')
        sys.exit(1)
    
    print(f'Config file: {config_file}')

    X, y = split_target(df)
    
    print(f'X shape: {X.shape}, y shape: {y.shape}')
    if config["step"] == 0:	
        step = end_train
        train_window = end_train
        print('None Step')
    else:
        step = config["step"]
        train_window = config["train_window"]
    assert train_window > 0, "Train window must be greater than 0"
    assert step > 0, "Step must be greater than 0"
    tot_iters = int((X.shape[0]-end_train)/step)
    tot_preds = X.shape[0]-end_train-1
    print(f'Running {tot_iters} iterations with {tot_preds} predictions')

    coefs, results = {}, {}
    coef_dates = []
    # results = {k: [] for k in models.keys()}

    # Run MODELS
    for (k, name) in enumerate(config['models']):
        cntr = end_train
        # module = importlib.import_module(mod)
        print(name[-5:])
        if name[-5:] == ".yaml":
            model_config = read_config(name)
            name = model_config['name']
            model = getattr(importlib.import_module(models[name][0]), models[name][1])
            model = model(**model_config['params'])
            config['models'][k] = name
        else:
            model = getattr(importlib.import_module(models[name][0]), models[name][1])
            model = model()
        coefs[name] = np.zeros((tot_iters+1, X.shape[1]))
        results[name] = np.zeros((tot_preds+1))
    
        print(f'Running {name} model from {models[name][0]} with {models[name][1]}...')
        for cntr in range(end_train, X.shape[0], step):

            X_train, y_train = X.iloc[(cntr -train_window):cntr,:], y.iloc[(cntr - train_window):cntr]
            model.fit(X_train, y_train)

            pred_cntr = cntr + step if cntr + step < X.shape[0] else X.shape[0]
            X_test = X.iloc[cntr:pred_cntr,:]
            preds = model.predict(X_test)
            # print('preds :', preds)
            idx = ((cntr-end_train)//step)
            coefs[name][idx, :] = model.coef_
            
            if len(coef_dates) != coefs[name].shape[0]:
                coef_dates.append(X_train.index[-1])
            results[name][cntr-end_train:pred_cntr-end_train] = preds
            cntr += step

        print("shape results: ", len(results[name]))
        print("shape coefs: ", coefs[name].shape)
    # print(os.path.dirname(os.path.abspath(__file__)))

    new_folder = config['name']+"_"+str(config['step'])+"_"+str(config['train_window'])+"/"
    path = os.path.join(config['output_path'], new_folder)
    if not os.path.exists(path):
        os.makedirs(path)
        print('Making new folder:', path)
    for k in config['models']:
        # np.save(f'{path}_{k}_results.npy', results[k])
        coefs_df = pd.DataFrame(coefs[k], columns=X.columns)
        print(coefs_df.shape)
        print(len(coef_dates))
        print('coef dates: ', coef_dates)
        coefs_df['date'] = coef_dates
        print(coefs_df.head())

        coefs_df.to_csv(f'{path}{k}_coefs.csv')
        print(f'{k} coefs saved to {path}{k}_coefs.csv')
    res_df = pd.DataFrame.from_dict(results)
    print(X.index[end_train:])
    res_df['date'] = X.index[end_train:]
    print(res_df.head())
    res_df.to_csv(f'{path}python_results.csv') 
    print(f'Results saved to {path}python_results.csv')