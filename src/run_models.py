# from multiple_experiments import Combined_Experiment
# from experiment import Experiment
from src_python.run_processing import ConfigParser, TimeSeriesDataProcessing#split_target, load_and_update_config_data, get_data_splits, read_config
# from src_python.run_processing import TimeSeriesDataProcessing
from src_python.res_utils import Visualizations#apply_and_summarize_metrics, display_summary
from src_python.models.utils import get_model, get_tuning_params, get_model_attrbs
import pandas as pd
import numpy as np
import sys
# import sklearn
# import importlib
import argparse
import os
from sklearn.model_selection import GridSearchCV



# def get_model_attrbs(name, X, y, config):
#     """
#     Get model attributes:
#     - Model name
#     - Model parameters
#     - Run name
#     Tune if specified in config
#     """
#     if type(name) == str:
#         model_name = name
#         params = {}
#         run_name = name
#     elif type(name) == dict:
#         run_name = list(name.keys())[0]
#         if 'name' not in name[run_name]:
#             raise ValueError('Model dictionary must have keys "name" and "params"')
#             exit(1)
        
#         model_name = name[run_name]['name']
#         if 'params' in name[run_name]:
#             params = name[run_name]['params']
#         else:
#             params = {}
#     else:
#         raise ValueError('Model name must be a string or a dictionary')
#         exit(1)

#     if config.get('tune', False):
#         # print(f'Tuning model {model_name}...')
#         params, surfix = tune_model(model_name, params, X, y, config)
#         run_name += surfix

#     model_class = get_model(model_name)
#     return run_name, model_class, params


def run_models(i, df, config):
    """
    Run models for each group of data
    - gets model attributes
    - Tune if specified
    - Store results and coefficients
    - Generates HTML summary
    """
    df_train_valid = df.dropna()
    n, _ = df_train_valid.shape # Get Number of Rows for Validation and Training

    if n == 0: return # No data to train on
    
    end_train = config['end_train_idx'] if 'end_train_idx' in config.keys() else int(n * config['train_ratio'])

    # Store base models
    base_errors_sum_df = store_base_predictions(df_train_valid[:end_train], config["final_output"], str(i))

    print(f'Running for {n} rows\nEnd Train: {end_train}')

    ### Data Prep for Training
    X, y = TimeSeriesDataProcessing.split_target(df_train_valid, target=config['target'])  
    X_pred, y_pred = TimeSeriesDataProcessing.split_target(df.iloc[n:, :], target=config['target'])

    print(f'X shape: {X.shape}, y shape: {y.shape}')
    print(f'Prediction X shape: {X_pred.shape}')    

    coefs, fit_results, results = {}, {}, {}
    last_insample, last_pred = {}, {}
    coef_dates = []
    results_dates = X.index[end_train:] if end_train != n else X.index

    # Run MODELS
    for model_info in config['python_models']:
        run_name,model_class, params = get_model_attrbs(model_info)

        if config.get('tune', False):
            print(f'Tuning model {run_name}...')
            params, cv_results, surfix = tune_model(run_name, params, X, y)
            store_tuning_results(params, cv_results, run_name, config)
            run_name += surfix
        print(f'Running model {run_name}...')
        
        model = model_class(**params)
        # print('Running model:', run_name)
        if config.get('run', True):
            adap_update = config.get('adap_update', 1.0)
            fit_results[run_name], results[run_name], coefs[run_name] = run_train_test(model, X, y, config['step'], config['train_window'], end_train, adap_update)
            if df.shape[0] != end_train and X_pred.shape[0] > 0:
                # print(f'End Train: {end_train}, n: {n}, results: {results[run_name].shape}')
                print(f'Predicting for values without ground truth: {X_pred.shape}, {y_pred.size}')
                last_pred[run_name] = format_results(model.predict(X_pred), X_pred.index)
            in_tw = min(end_train, config['train_window'])
            # print(" TW: ", in_tw, X.iloc[-min(n, in_tw):,:].shape)
            last_insample[run_name] = format_results(model.predict(X.iloc[-min(n, in_tw):,:]), X.index[-min(n,in_tw):])

            print(f'{coefs[run_name].iloc[0, :]}, {results[run_name].shape}')
            
        print(f'Running {run_name} complete\n')
    if config.get('run', True):
        out_dict = {
            "coefs": coefs,
            "in-sample predictions": fit_results,
            "last in-sample": last_insample,
        }
        if n != end_train:
            out_dict["out-of-sample predictions"] = results
        if X_pred.shape[0] > 0:
            out_dict["last predictions"] = last_pred
        
        errors_sum_df = store_coefs_results(out_dict, 
                                                df, config["final_output"], target_name=config['target'], additional_path_str=str(i))
        # export_html(errors_sum_df, base_errors_sum_df, config, i)
        # print(errors_sum_df)
        # print(base_errors_sum_df)   
        
        # if config.get('plot',True):
        #     plot_(results, y.iloc[ end_train:], config, i)

def get_predictions(X, results, coefs, step) -> np.array:
    """
    Get predictions for values without ground truth
    """
    preds = np.zeros((X.shape[0], 1))
    for i in range(0, X.shape[0], step):
        idx = i//step
        preds[i:i+step] = np.dot(X.iloc[i:i+step, :], coefs[idx, :len(coefs[idx])])
    return preds

def format_results(list_of_predictions, dates) -> pd.DataFrame:
    """
    Format predictions for output
    """
    results = pd.DataFrame(list_of_predictions, columns=['prediction'])
    results['date'] = dates
    results.set_index('date', inplace=True)
    return results

def run_train_test(model, X, y, step, train_window, end_train, adap_update=1.0) -> tuple:
    """
    For each step:
    - Training Model Function for one split of data
    - Predict until the next step
    """
    n = X.shape[0]
    static = step <= 0

    step =  n - end_train + 1  if step <= 0 else step
    train_window = train_window = n if train_window <= 0 else train_window


    n_oosample = n-end_train
    if n_oosample == 0:
        print('Training on all data')
        tot_iters = 1
        n_insample = train_window
        steps = [n]
        insample_results = np.zeros((n_insample))
        insample_dates = X.iloc[-min(n_insample, end_train):, :].index
    else:
        tot_iters = int((n-end_train)/step) + 2 # Include final estimation
        n_insample = min(end_train, train_window) if static else min(train_window, step)
        
        steps = list(range(end_train, n+1, step))
        if ((n -end_train) % step != 0): 
            print(f'Adding final estimation...')
            steps.append(n+1)
            
        # Assumption: if step < train_window, then enough to represent the data
        tot_n_insample = n_insample*(len(steps)-2) + min(end_train, n_insample) # Consider that the first iteration is not necessarily a full training window
        last_idx = 0 if static else -2
        # print('Total Insample:', tot_n_insample)
        # print('Mult', n_insample*(len(steps)-2), min(end_train, n_insample))

        insample_results = np.zeros(tot_n_insample)
        # insample_dates = X.iloc[:end_train].index
        insample_dates =[]


        # insample_dates = X.iloc[max(0, end_train-train_window):steps[last_idx]].index

    print('Insample shapes:', insample_results.shape)
    # print(len(steps), n, end_train, n!=end_train, len(steps) == 1, (n!=end_train and len(steps) == 1))
        
    print("Steps: ", len(steps))

    coefs = np.zeros((tot_iters, X.shape[1]+1))
    results = np.zeros((n_oosample))
    coef_dates = []

    coef_idx, insample_idx = 0, 0
    for cntr in steps:
        # print(f'Running for training until {cntr}...')

        # Train Model
        if (cntr -train_window)-1 < 0:
            X_train, y_train = X.iloc[:cntr,:], y.iloc[:cntr]
        else:
            X_train, y_train = X.iloc[(cntr -train_window):cntr,:], y.iloc[(cntr - train_window):cntr]
        if (cntr -train_window)-1 > 0 and n_oosample == 0:
            assert X_train.shape[0] == train_window
        model.fit(X_train, y_train)
        if coef_idx>1 and adap_update < 1 and adap_update>0:
            model.coef_ = adap_update*model.coef_ + (1-adap_update)*coefs[coef_idx-1, :len(model.coef_)]
        
        # Save Coefficients
        coefs[coef_idx, :len(model.coef_)] = model.coef_
        if hasattr(model, 'intercept_') and model.intercept_ is not None:
            coefs[coef_idx, -1] = model.intercept_
        elif model.coef_.shape[0] == X.shape[1]:
            coefs[coef_idx, -1] = 0
        if len(coef_dates) != coefs.shape[0]:
            coef_dates.append(X_train.index[-1])
        coef_idx += 1

        if cntr == n+1:
            print('Final Estimation, No Predictions')
            break
        
        # Out of Sample Predictions
        if end_train == n:
            X_test = X
            preds = model.predict(X_test)
            results = preds
        else:
            pred_cntr = cntr + step if cntr + step + 1 <= n else n+1
            X_test = X.iloc[cntr:pred_cntr,:]
            preds = model.predict(X_test)
            results[cntr-end_train:pred_cntr-end_train] = preds

        # In Sample Predictions
        if cntr != n+1:
            # print(f'In fit prediction',step,  X_train.iloc[-min(n_insample, X_train.shape[0]):, :].shape, 'for training until', X_train.index[-1])
            X_insample = X_train.iloc[-min(n_insample, X_train.shape[0]):, :]
            next_idx = insample_idx + X_insample.shape[0]
            insample_results[insample_idx:next_idx] = model.predict(X_insample)
            if X_insample.shape[0] >0: 
                insample_dates += X_insample.index.tolist()
            else:
                insample_dates.append(X_insample.index[-1])
            insample_idx = next_idx 

        

    if results.shape[0] == 0:
        print('No Out of Sample Predictions')
    else:
        results_dates = X.index[end_train:] if end_train != n else X.index
        results = format_results(results, results_dates)

    coefs = pd.DataFrame(coefs, columns=list(X.columns)+['intercept'])
    coefs['date'] = coef_dates
    
    insample_results = format_results(insample_results, insample_dates)
    # print(insample_dates)
    
    # insample_results = pd.DataFrame(insample_results, index=insample_dates, columns=['prediction'])
    assert insample_results.isna().sum().sum() == 0
    assert results.isna().sum().sum() == 0
    assert coefs.isna().sum().sum() == 0
    return insample_results, results, coefs



def tune_model(model_name, params, X, y) -> dict:
    """
    Tuning Function:
    - Retruns best parameters for model
    - Stores tuning results
    """
    model_class = get_model(model_name)

    print(f"Tuning model {model_name}...")
    if params == {}:
        params = get_tuning_params(model_name)
    
    if params == {}:
        print(f"Skipping tuning for {model_name}")
        return {}, ''
    
    for v in params.values(): 
        if type(v) != list: 
            print(f"Skipping tuning for {model_name}")
            return params, ''

    grid_search = GridSearchCV(model_class(), params, cv=5, scoring='neg_mean_squared_error')
    grid_search.fit(X, y)
    print(f"Best parameters for {model_class}: {grid_search.best_params_}")
    # store_tuning_results(grid_search, model_name, config)

    return grid_search.best_params_, grid_search.cv_results_, '_tuned'


'''
Store Information:
- Store base model predictions
- Store coefficients and combination predictions
- Store tuning results
- Store errors
'''
def store_base_predictions(df, dir_path, additional_str):
    # if end_train == df.shape[0]: 
    #     pred_df = df
    # else:
    #     pred_df = df[end_train:]
    if not os.path.exists(dir_path): os.makedirs(dir_path)
    # res_path = os.path.join(path, 'in-sample predictions')

    # if not os.path.exists(path): os.makedirs(path)
    print('-'*50, '\n', '-'*50, '\n', f'Storing base model results for {additional_str}...')
    
    df.reset_index().to_csv(os.path.join(dir_path, f"{additional_str}_Base Model Predictions.csv"), index=False)
    print(df.head())
    print('-'*50, '\n', 'Results stored for: base model')
    print(f'Base results saved to {dir_path}/{additional_str}_Base Model Predictions.csv')
    base_models = df.drop(config['target'], axis=1)
    _, _, base_errors_sum = Visualizations.apply_and_summarize_metrics(base_models, df[config['target']], base_models.columns, 0)
    return base_errors_sum

def store_coefs_results(storing, df, path, target_name='BQ', additional_path_str=''):
    """
    Store Coefficients and Results:
    - storing dictionary with keys name of folder and values as dictionary of results
    - config dictionary with keys for storing paths
    """

    cols = df.columns.tolist()
    cols.remove(target_name)
    cols.append('intercept')
    # print('-'*50, '\n', '-'*50, '\n', f'Columns: {cols}')

    target = df[target_name]
    if 'out-of-sample predictions' in storing.keys():
        target = target[storing['out-of-sample predictions'][list(storing['out-of-sample predictions'].keys())[0]].index]

    # Store Results
    if not os.path.exists(path): os.makedirs(path)


    to_store = {}
    for folder, val_dict in  storing.items():
        folder_path = os.path.join(path, folder)
        to_store[folder] = (folder_path, val_dict)
        if not os.path.exists(folder_path): os.makedirs(folder_path)
    
    errors = {}
    errors_summaries = {}
    base_to_store = {}
    
    print(f'Storing predictions for ', list(storing['coefs'].keys()), '...')
    for k in storing['coefs'].keys():
        k = list(k.keys())[0] if type(k) == dict else k
        for name, (folder_path, val_dict) in to_store.items():
            # print(f'Storing {str.upper(name)} for {k}...')
            if k not in val_dict.keys():
                continue
            curr_df = val_dict[k]
            curr_df.to_csv(f'{folder_path}/{additional_path_str}_{k}.csv')

            if name =='out-of-sample predictions' or name == 'in-sample predictions':
                if name not in errors.keys(): 
                    errors[name] = []
                    errors_summaries[name] = []
                target = df[target_name].loc[curr_df.index]


                curr_df.columns = [k]
                base_to_store[name] = df.loc[curr_df.index, :]

                _, curr_errors, errors_summary = Visualizations.apply_and_summarize_metrics(curr_df, target, [k], 0)
                errors[name].append(errors)
                # print(target.shape, res_df.shape)
                errors_summaries[name].append(errors_summary)
    print('Predictions stored to ', path)
    cols.remove('intercept')
    # df.set_index('date', inplace=True)
    for k in errors.keys():

        store_base_predictions(base_to_store[k], dir_path=os.path.join(path, k), additional_str=f'{additional_path_str}')

        errors_sum_df = pd.concat(errors_summaries[k], axis=0)
        res_index = list(storing[k].values())[0].index
        _, base_errors, base_errors_sum = Visualizations.apply_and_summarize_metrics(df[cols].loc[res_index, :], df[target_name].loc[res_index], cols, 0) 

        export_html(errors_sum_df, base_errors_sum, os.path.join(path, k), i)


    
    return errors_sum_df
        

def export_html(errors_sum_df, base_errors_sum_df, errors_path, i):
    # errors_path = config['final_output']    
    # errors_path = os.path.join(config['final_output'], 'errors')
    # if not os.path.exists(errors_path): os.makedirs(errors_path)
    fin_path = f'{errors_path}/{i}_errors.csv'
    print(f'Errors saved to {fin_path}')

    errors_sum_df = pd.concat([base_errors_sum_df, errors_sum_df], axis=0)

    print(errors_sum_df[["abs_error_max", "ap_error_mean", "ap_error_std"]])
    if os.path.isfile(fin_path):
        past_errors_df = pd.read_csv(fin_path)
        
        past_errors_df.set_index('Model', inplace=True)
        errors_sum_df = pd.concat([past_errors_df, errors_sum_df], axis=0)
        errors_sum_df.to_csv(fin_path)
        print(f'Combined errors saved to {fin_path}')
    else:   
        errors_sum_df.to_csv(fin_path)
        print(f'Errors saved to {fin_path}')
    # print(errors_sum_df)
    Visualizations.display_summary(errors_sum_df, drop_columns=['quantile'], outpath=f'{errors_path}')
    
def store_tuning_results(best_params, cv_results, model_name, config):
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
        f.write(str(best_params))
    print(f"Best parameters for {model_name} saved to {best_params_path}")

    results_df = pd.DataFrame(cv_results)
    results_path = os.path.join(path, f"{model_name}_gridsearch_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"Grid search results for {model_name} saved to {results_path}")
    return


# def nullable_type(val, dtype):
#     if val == '': return None
#     return dtype(val)
# def nullable_str(val):
#     return val if val != '' else None
# def nullable_float():
#     return lambda x: nullable_type(x, float)
# def nullable_int():
#     return lambda x: nullable_type(x, int)


if __name__ == '__main__':
    # python3 run_models flag config_file data_path train_ratio
    print("Starting Python Run...", "-"*50, "\n")
    
    parser = argparse.ArgumentParser(prog='Combine Predictions', description='Estimate coefficients for individual prediction models')
    parser.add_argument('config_file', type=str, help='Path to configuration file')
    arg_info = {
        # 'config_file': 'Path to configuration file',
        'train_file': ('f', 'Path to data file'),
        'train_ratio': ('r', 'Training ratio'),
        'output_path': ('o', 'Output directory'),
        'name': ('n', 'Name of the experiment'),
        'train_window': ('w', 'Training window'),
        'adap_update': ('a', 'Adaptive update'),
        'split_day': ('t', 'Split day'),
        'step': ('s', 'Step'),
    }
    for arg_name, (flag, help_str) in arg_info.items():
        parser.add_argument(f'-{flag}', f'--{arg_name}', nargs='?', type=str, const='', help=help_str)

    args = parser.parse_args()
    # print(f'Config File: {args.config_file}')
    # print(f'Data File: {data_file}', f'Train Ratio: {train_ratio}', f'Output Directory: {out_dir}', f'Name: {name}', f'Train Window: {train_window}', f'Adaptive Update: {adap_update}', f'Split Day: {split_day}', f'Step: {step}')


    if len(sys.argv) < 2:
        print("Please provide a configuration file.")
        sys.exit(1)
    print("-------------------------------Processing Data....-----------------------------")

    df, config = ConfigParser.load_and_update_config_data(**vars(args))

    #### Get config parameters



    dfs = TimeSeriesDataProcessing.get_data_splits(df, config)

    print("-------------------------------Running Models....-----------------------------")
    print(f'------------------------------- Configurations ----------------------------------')
    for k, v in config.items():
        if k == 'python_models':
            print(f'{k}:')
            for model in v:
                print(f'\t{model}')
            continue
        elif k == 'julia_models':
            continue
        print(f'{k}: {v}')
    for i, df in enumerate(dfs):
        print(f'Running for group {i}')
        run_models(i, df, config)
    print(f'-'*70)
    print(f'------------------------------- Finished Python Run ----------------------------------')
    print(f'-'*70)
    