from multiple_experiments import Combined_Experiment
from experiment import Experiment
from data.utils import read_config, read_raw_data_csv, split_train_test, split_target
import pandas as pd
import numpy as np
import sys
import sklearn
import importlib
if __name__ == '__main__':
    # python3 run_models flag config_file data_path train_ratio
    
    if len(sys.argv) == 4:
        config_file = sys.argv[1]
        data_file = sys.argv[2]
        train_ratio = sys.argv[3]
        
        # Get config file
        print(f'Training Model using config file : {config_file}')
        config = read_config(config_file)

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
    models = {
        "lin_reg": ("sklearn.linear_model","LinearRegression"),
        "lasso": ("sklearn.linear_model","Lasso"),
        "ridge": ("sklearn.linear_model","Ridge"),
        "simple_avg": ("models.model","SimpleAverage"),
    }
    tot_iters = int(X.shape[0]-end_train/config["step"])
    tot_preds = X.shape[0]-end_train
    print(f'Running {tot_iters} iterations with {tot_preds} predictions')  

    coefs = {k: np.zeros((tot_iters, X.shape[1])) for k in models.keys()}
    results = {k: [] for k in models.keys()}
    for (k, (mod, model)) in models.items():

        print(f'Running {model} model from {mod}')
        cntr = end_train
        # module = importlib.import_module(mod)
        model = getattr(importlib.import_module(mod), model)
        model = model()

        for cntr in range(end_train, X.shape[0], config["step"]):
            X_train, y_train = X.iloc[cntr - config["train_window"]:cntr,:], y.iloc[cntr - config["train_window"]:cntr]
            model.fit(X_train, y_train)
            pred_cntr = cntr + config["step"] if cntr + config["step"] < X.shape[0] else X.shape[0]
            X_test = X.iloc[cntr:pred_cntr,:]
            preds = model.predict(X_test)

            results[k].append(preds)
            print(cntr-end_train)
            coefs[k][cntr-end_train, :] = model.coef_
            cntr += config["step"]
        print("shape results: ", len(results[k]))
        print("shape coefs: ", coefs[k].shape)
    # print(os.path.dirname(os.path.abspath(__file__)))
    print(results)
    print(coefs)
    
    # if int(sys.argv[1]) == 0:
    #     experiment = Experiment()
    #     experiment.read_config(config_file)
    #     # experiment.get_data()
    #     # data_dict = tuning_pipeline.split_train_test(df)
    #     experiment.train(data_dict)
    #     experiment.evaluate()
    # else:
    #     print('Training multiple models...')
    #     comb_exp = Combined_Experiment()
    #     comb_exp.read_config(config_file)
    #     comb_exp.init_experiments(data_dict)
    #     # comb_exp.get_data()
    #     # data_dict = tuning_pipeline.split_train_test(df)
    #     comb_exp.train_all()
    #     comb_exp.evaluate_all()
        # ARG1: config 