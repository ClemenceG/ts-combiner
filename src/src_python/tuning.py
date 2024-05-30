import importlib
import pandas as pd
import os
import numpy as np
import sys



from sklearn.linear_model import LinearRegression, Lasso, Ridge
from models import SimpleAverage, PCR, get_model
import importlib
from sklearn.model_selection import GridSearchCV

from data.utils import read_config, read_raw_data_csv, split_train_test, split_target


models = {
    "coorddescent": ("sklearn.linear_model", "LinearRegression", {'fit_intercept': [True, False]}),
    "lasso": ("sklearn.linear_model", "Lasso", {'alpha': [0.1, 0.5, 1.0]}),
    "ridge": ("sklearn.linear_model", "Ridge", {'alpha': [0.1, 0.5, 1.0]}),
    "simple_avg": ("models", "SimpleAverage", {}),
    "pcr": ("models", "PCR", {'n_components': [1, 2, 3]}),
    # Add other models as needed with their hyperparameters
}

def load_data_and_config(config_file):
    if config_file == '':
        print("Specify accessible data file")
        print(f'{sys.argv[1]} not found')
        sys.exit(1)
    
    print("Training Model using config file :", config_file)
    config = read_config(config_file)
    train_file = config['data']['train_file']
    
    if 'test_file' in config.keys():
        test_file = config['data']['test_file']
        data_dict = {"train": read_raw_data_csv(train_file, drop_cols=['Unnamed: 6']), "test": read_raw_data_csv(test_file, drop_cols=['Unnamed: 6'])}
        df = pd.concat([data_dict['train'], data_dict['test']], axis=1)
        train_ratio = data_dict['train'].shape[0] / df.shape[0]
    elif 'train_ratio' in config.keys():
        df = read_raw_data_csv(train_file, drop_cols=['Unnamed: 6'])
        train_ratio = float(config['train_ratio'])
    else:
        df = read_raw_data_csv(train_file, drop_cols=['Unnamed: 6'])
        train_ratio = 0.8
    
    return df, config, train_ratio
    



    

def run_train_test(model, X, y, step, train_window, end_train):
    n = X.shape[0]
    tot_iters = int((n-end_train)/step) + 1
    tot_preds = n-end_train-1

    coefs = np.zeros((tot_iters, X.shape[1]))
    results = np.zeros((tot_preds))
    coef_dates = []

    for cntr in range(end_train+1, n+1, step):
        # Train Model
        X_train, y_train = X.iloc[max((cntr+1 -train_window), 0):cntr,:], y.iloc[max((cntr+1 - train_window),0):cntr]
        model.fit(X_train, y_train)

        # Predict
        pred_cntr = cntr + step if cntr + step + 1 <= n else n+1
        X_test = X.iloc[cntr:pred_cntr,:]
        preds = model.predict(X_test)


        # Save Coefficients
        idx = ((cntr-end_train)//step) 
        coefs[idx, :] = model.coef_
        if len(coef_dates) != coefs.shape[0]:
            coef_dates.append(X_train.index[-1])
        results[cntr-end_train-1:pred_cntr-end_train-1] = preds

    return results, coefs, coef_dates

def run_models(i, df, config, train_ratio):
    n, _ = df.shape
    end_train = int(df.shape[0] * train_ratio)

    print(f'Running for {n} rows')
    if config["step"] == 0:	
        step = n - end_train + 1 
        print('None Step')
    else:
        step = config["step"]
    if config["train_window"] == 0:
        train_window = df.shape[0]
    else:
        train_window = config["train_window"]
        assert train_window <= end_train, "Train window must be greater than 0"

    # print(f'Train ration: {train_window}')
    print(f'End Train: {end_train}')
    assert step > 0, "Step must be greater than 0"


    ### Data Prep for Training
    X, y = split_target(df)

    print(f'X shape: {X.shape}, y shape: {y.shape}')

    coefs, results = {}, {}
    coef_dates = []

    # Run MODELS
    for (k, name) in enumerate(config['models']):
        # cntr = end_train+1

        name, model, params = get_model(name)
        config['models'][k] = name

        if 'tune' in config.keys() and config['tune'] == True: 
            best_params = tune_model(model, params, X, y, step, train_window, end_train)
            model = model(**best_params)
        print(f'Running {name} model from {models[name][0]} with {models[name][1]}...')
        
        results[name], coefs[name], coef_dates = run_train_test(model, X, y, step, train_window, end_train)
        print(f'{name} model done')

    results_dates = X.index[end_train+1:]
    store_coefs_results(coefs, results, config, coef_dates, results_dates, i)

    
def store_coefs_results(coefs, results, config, coef_dates, results_dates, i):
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
        coefs_df.to_csv(f'{path}{i}_{k}_coefs.csv', index=False)
        print(f'{k} coefs saved to {path}{i}_{k}_coefs.csv')
    
    # Store Results
    res_df = pd.DataFrame.from_dict(results)
    res_df['date'] = results_dates
    print(res_df.head())
    res_df.to_csv(f'{path}{i}_python_results.csv') 
    print(f'Results saved to {path}{i}_python_results.csv')



def tune_model(model, params, X, y):
    grid_search = GridSearchCV(model, params, cv=5, scoring='neg_mean_squared_error')
    grid_search.fit(X, y)
    print(grid_search.best_score_)
    # print(grid_search.best_params_)
    
    # _log_hparam_search(grid_search)
    print(f"Best parameters for {model}: {grid_search.best_params_}")
    return grid_search.best_params_

    

# def _log_hparam_search(clf):

#     metric = self.cross_validation['scoring']

#     # Save the best model
#     best_model_path = os.path.join(self.model_output['path'], 'tuning', self.model['name'], 'best_model.joblib')
#     os.makedirs(os.path.dirname(best_model_path), exist_ok=True)

#     joblib.dump(clf.best_estimator_, best_model_path)
#     print(f"Best model saved to {best_model_path}")

#     # Log the GridSearchCV scores
#     score_log_path = os.path.join(self.score_output['path'], 'tuning', self.model['name'],'gridsearch_scores.txt')
#     os.makedirs(os.path.dirname(score_log_path), exist_ok=True)
#     with open(score_log_path, 'w') as score_file:
#         score_file.write(f"Best score for {metric} : {clf.best_score_}\n")
#         score_file.write(f"Best parameters: {clf.best_params_}\n")

#         for i, params in enumerate(clf.cv_results_['params'], 1):
#             score = clf.cv_results_['mean_test_score'][i - 1]
#             std = clf.cv_results_['std_test_score'][i - 1]
#             score_file.write(f"{i}. Params: {params}, Score: {score} +- {std}\n")

#     res = pd.DataFrame([clf.cv_results_['params'], clf.cv_results_['mean_test_score'], clf.cv_results_['std_test_score']], index=['params', metric, 'std'] ).T
#     res.to_csv(score_log_path[:-4]+'.csv')
#     print(f"GridSearchCV scores logged to {score_log_path}")
    
   
if __name__ == '__main__':
    print(sys.argv)

    if len(sys.argv) < 2:
        print("Please provide a configuration file.")
        sys.exit(1)
    
    config_file = sys.argv[1]
    df, config, train_ratio = load_data_and_config(config_file)
    
    if 'split_day' in config.keys() and config['split_day'] > 0:
        group_hr = df.index.hour.astype(int) // int(config['split_day'])
        dfs = [df[group_hr == i] for i in range(int(24 / int(config['split_day'])))]
    else:
        dfs = [df]
    
    for i, df_group in enumerate(dfs):
        print(f'Running for group {i}')
        run_models(i, df_group, config, train_ratio)
    
    
    # ARG1: config 

    # train_dict = None
    # if len(data_fn) >= 0:
    #     df = read_raw_data_csv(sys.argv[2])
    #     print('Using data from ', sys.argv[2])

    #     try:
    #         ratio = float(ratio)
    #         print('Conserving training as {ratio} of original.')
    #         data_dict = split_train_test(df, train_ratio=ratio, store=False)
    #         df = data_dict['train']
    #     except ValueError:
    #         print('Training on entire dataset')

        
    #     X, y = split_target(df)
    #     train_dict = {'X': X, 'y':y}

    train_dict=None
    tuning_pipeline = TuningPipeline(config_file=config_file, data_dict=train_dict)
    # df = tuning_pipeline.get_processed_data()
    tuning_pipeline.run()
