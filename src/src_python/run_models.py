# from multiple_experiments import Combined_Experiment
# from experiment import Experiment
from data.utils import read_config, read_raw_data_csv, split_train_test, split_target
import pandas as pd
import numpy as np
import sys
import sklearn
import importlib
import os
# import julia
# from julia.Main import MyModels

models = {
    "lin_reg": ("sklearn.linear_model","LinearRegression"),
    "lasso": ("sklearn.linear_model","Lasso"),
    "ridge": ("sklearn.linear_model","Ridge"),
    "simple_avg": ("models","SimpleAverage"),
    "pcr": ("models","PCR"),

    # "qr_decomposition": ("MyModels", "QRDecomposition"),
    # "backslash": ("MyModels", "Backslash"),
    # "inverse": ("MyModels", "Inverse"),
    # "cholesky": ("MyModels", "CholeskyDecomposition"),
    # "glm": ("MyModels", "GLM"),
    # "linear_constrained": ("MyModels", "LinearConstrained"),
    # "pseudo_inverse": ("MyModels", "PseudoInverse")
}

def run_models(i, df, config, train_ratio):
        n, _ = df.shape
        end_train = int(df.shape[0] * train_ratio)

        print(f'Running for {n} rows')
        if config["step"] == 0:	
            step = n - end_train
            print('None Step')
        else:
            step = config["step"]
        if config["train_window"] == 0:
            train_window = df.shape[0]
        else:
            train_window = config["train_window"]
            assert train_window <= end_train, "Train window must be greater than 0"

        print(f'Train ration: {train_window}')
        print(f'End Train: {end_train}')
        assert step > 0, "Step must be greater than 0"
        tot_iters = int((n-end_train)/step)
        tot_preds = n-end_train-1

        print(f'Running {tot_iters} iterations with {tot_preds} predictions')

        ### Data Prep for Training
        X, y = split_target(df)

        print(f'X shape: {X.shape}, y shape: {y.shape}')

        coefs, results = {}, {}
        coef_dates = []

        # Run MODELS
        for (k, name) in enumerate(config['models']):
            # cntr = end_train+1

            # Check if model is a yaml file
            if name[-5:] == ".yaml":
                model_config = read_config(name)
                name = model_config['name']
                model = getattr(importlib.import_module(models[name][0]), models[name][1])
                model = model(**model_config['params'])
                config['models'][k] = name
            else:
                model = getattr(importlib.import_module(models[name][0]), models[name][1])
                model = model()

            coefs[name] = np.zeros((tot_iters, X.shape[1]))
            results[name] = np.zeros((tot_preds))
        
            print(f'Running {name} model from {models[name][0]} with {models[name][1]}...')
            for cntr in range(end_train+1, n, step):

                # Train Model
                X_train, y_train = X.iloc[max((cntr -train_window), 0):cntr,:], y.iloc[max((cntr - train_window),0):cntr]
                model.fit(X_train, y_train)

                # Predict
                pred_cntr = cntr + step if cntr + step <= n else n+1
                X_test = X.iloc[cntr:pred_cntr,:]
                preds = model.predict(X_test)
                # print(f'X_test shape: {X_test.index[0]}')
                # Save Coefficients)))
                idx = ((cntr-end_train)//step) -1
                coefs[name][idx, :] = model.coef_
                if len(coef_dates) != coefs[name].shape[0]:
                    coef_dates.append(X_train.index[-1])
                # print(f'Preds shape: {preds.shape}') 
                # print(f'pred_cntr - cntr: {pred_cntr- end_train}')
                # print("Results results: ", len(results[name][cntr-end_train-1:(pred_cntr-cntr)-1]))  
                # Save Results
                # try :
                #     print(f'cntr: {cntr-end_train-1}, pred_cntr: {pred_cntr-end_train-1}')
                results[name][cntr-end_train-1:pred_cntr-end_train-1] = preds
                # except Exception as e:
                #     print(f'Error: {e}')
                #     print(f'Name: {X_test.index}')
                #     print(f'Preds shape: {preds}')
                #     print(f'cntr: {cntr-end_train-1}, pred_cntr: {pred_cntr-end_train-1}')
                #     print(f'Results: {len(results[name])}')
                #     print(f'Results shape: {len(results[name][cntr-end_train-1:pred_cntr-end_train-1])}')
                #     exit(1)
                # cntr += step

            print("shape results: ", len(results[name]))
            print("shape coefs: ", coefs[name].shape)
        # print(os.path.dirname(os.path.abspath(__file__

        # Store Results and Coefficients
        new_folder = config['name']+"_"+str(config['step'])+"_"+str(config['train_window'])+"_"+str(config['split_day'])+"/"
        path = os.path.join(config['output_path'], new_folder)
        if not os.path.exists(path):
            os.makedirs(path)
            print('Making new folder:', path)

        # Store Coefficients for each model
        for k in config['models']:
            # np.save(f'{path}_{k}_results.npy', results[k])
            coefs_df = pd.DataFrame(coefs[k], columns=X.columns)
            print(coefs_df.shape)
            coefs_df['date'] = coef_dates
            print(coefs_df.head())
            coefs_df.to_csv(f'{path}{i}_{k}_coefs.csv')
            print(f'{k} coefs saved to {path}{i}_{k}_coefs.csv')
        
        print(f'Preds shape: {X.index[end_train+1:]}') 
        print("Results results: ", len(results[name]))  
        # Store Results
        res_df = pd.DataFrame.from_dict(results)
        res_df['date'] = X.index[end_train+1:]
        print(res_df.head())
        res_df.to_csv(f'{path}{i}_python_results.csv') 
        print(f'Results saved to {path}{i}_python_results.csv')

if __name__ == '__main__':
    # python3 run_models flag config_file data_path train_ratio
    print("Running models...")
    print(sys.argv)

    # Check if data_file and train_ratio are provided

    config_file = sys.argv[1]
    data_file = sys.argv[2]
    train_ratio = sys.argv[3]
    if not(data_file == ''):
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
            train_ratio = float(train_ratio)
            assert train_ratio <= 1 and train_ratio >= 0, "Train Ratio must be between 0,1"
            print(f'Splitting {data_file} into train/test data with train ratio {train_ratio}') 

    
    elif not(config_file == ''):
        config_file = sys.argv[1]
        print("Training Model using config file :", config_file)
        config = read_config(config_file)
        train_file = config['data']['train_file']
        if 'test_file' in config.keys():
            test_file = config['data']['test_file']
            data_dict = {"train": read_raw_data_csv(train_file, drop_cols = ['Unnamed: 6']), "test": read_raw_data_csv(test_file, drop_cols = ['Unnamed: 6'])}
            df = pd.concat([data_dict['train'], data_dict['test']], axis=1)
            train_ratio = data_dict['train'].shape[0] / df.shape[0]

        elif 'train_ratio' in config.keys():
            df = read_raw_data_csv(train_file, drop_cols = ['Unnamed: 6'])
            train_ratio = float(config['train_ratio'])
    else:
        print("Specify accessible data file")
        print(f'{sys.argv[1]} not found')
        sys.exit(1)
    
    print(f'Config file: {config_file}')

    #### Get config parameters
    if 'split_day' in config.keys() and config['split_day'] > 0:
        group_hr = df.index.hour.astype(int) // int(config['split_day'])
        print('Group Hour Value Count', group_hr.value_counts())
        dfs = [df[group_hr == i] for i in range(int(24/int(config['split_day'])))]
        print('Number of Groups:', len(dfs))
    else:
        dfs = [df]
    for i, df in enumerate(dfs):
        print(f'Running for group {i}')
        run_models(i, df, config, train_ratio)

    