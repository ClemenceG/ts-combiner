# from multiple_experiments import Combined_Experiment
# from experiment import Experiment
from data_utils import split_target, load_and_update_config_data, get_data_splits
from res_utils import apply_and_summarize_metrics, display_summary
from models.utils import get_model, get_tuning_params
import pandas as pd
import numpy as np
import sys
# import sklearn
# import importlib
import os
from sklearn.model_selection import GridSearchCV

def get_model_attrbs(name, X, y, config):
    """
    Get model attributes:
    - Model name
    - Model parameters
    - Run name
    Tune if specified in config
    """
    if type(name) == str:
        model_name = name
        params = {}
        run_name = name
    elif type(name) == dict:
        run_name = list(name.keys())[0]
        if 'name' not in name[run_name]:
            raise ValueError('Model dictionary must have keys "name" and "params"')
            exit(1)
        
        model_name = name[run_name]['name']
        if 'params' in name[run_name]:
            params = name[run_name]['params']
        else:
            params = {}
    else:
        raise ValueError('Model name must be a string or a dictionary')
        exit(1)

    if config.get('tune', False):
        # print(f'Tuning model {model_name}...')
        params, surfix = tune_model(model_name, params, X, y, config)
        run_name += surfix

    model_class = get_model(model_name)
    return run_name, model_class, params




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

    end_train = config['train_last_date'] if 'train_last_date'in config.keys() else int(n * config['train_ratio'])

    # Store base models
    base_errors_sum_df = store_base_predictions(df_train_valid, config, i, end_train)

    print(f'Running for {n} rows\nEnd Train: {end_train}')
    step =  n - end_train + 1  if config["step"] <= 0 else config["step"]	
    train_window = train_window = n if config["train_window"] <= 0 else config["train_window"]

    ### Data Prep for Training
    X, y = split_target(df_train_valid, target=config['target'])  
    X_pred, y_pred = split_target(df.iloc[n:, :], target=config['target'])

    print(f'X shape: {X.shape}, y shape: {y.shape}')
    print(f'Prediction X shape: {X_pred.shape}')    

    coefs, results, preds = {}, {}, {}
    coef_dates = []
    results_dates = X.index[end_train:] if end_train != n else X.index

    # Run MODELS
    for model_info in config['python_models']:
        print(f'Running model {model_info}...')
        run_name, model_class, params = get_model_attrbs(model_info, X, y, config)
        
        model = model_class(**params)
        # print('Running model:', run_name)
        if config.get('run', True):
            adap_update = config.get('adap_update', 1.0)
            results[run_name], coefs[run_name], coef_dates = run_train_test(model, X, y, step, train_window, end_train, adap_update)
            if df.shape[0] != end_train:
                # print(f'End Train: {end_train}, n: {n}, results: {results[run_name].shape}')
                print(f'Predicting for values without ground truth: {X_pred.shape}, {y_pred.size}')
                preds[run_name] = model.predict(X_pred)
            print(f'{coefs[run_name][0, :]}, {results[run_name].shape}')
            
    
    if config.get('run', True):
        y_valid = y.iloc[end_train:] if end_train != n else y
        errors_sum_df = store_coefs_results(coefs, results, preds, config, coef_dates, results_dates, df, i, y_valid)
        print(errors_sum_df)
        print(base_errors_sum_df)   
        export_html(errors_sum_df, base_errors_sum_df, config, i)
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


def run_train_test(model, X, y, step, train_window, end_train, adap_update=1.0) -> tuple:
    """
    For each step:
    - Training Model Function for one split of data
    - Predict until the next step
    """
    n = X.shape[0]

    tot_iters = int((n-end_train)/step) + 2 # Include final estimation
    tot_preds = n-end_train
    if end_train == n:
        tot_iters = 1
        tot_preds = n
        

    coefs = np.zeros((tot_iters, X.shape[1]+1))
    results = np.zeros((tot_preds))
    coef_dates = []

    # print('end_train:', end_train)
    # print('X_shape:', X.shape)
    steps = list(range(end_train, n+1, step))
    print(len(steps), n, end_train, n!=end_train, len(steps) == 1, (n!=end_train and len(steps) == 1))
    if ((n+1 -end_train) % step != 0) or (n != end_train and len(steps) == 1): 
        print(f'Adding final estimation...')
        steps.append(n+1)


    print("Steps: ", steps)
    idx = 0
    for cntr in steps:
        

        print(f'Running for training until {cntr}...')

        # Train Model
        if (cntr -train_window)-1 < 0:
            X_train, y_train = X.iloc[:cntr,:], y.iloc[:cntr]
        else:
            X_train, y_train = X.iloc[(cntr -train_window):cntr,:], y.iloc[(cntr - train_window):cntr]
        if (cntr -train_window)-1 > 0:
            assert X_train.shape[0] == train_window
        model.fit(X_train, y_train)
        if idx>1 and adap_update < 1 and adap_update>0:
            model.coef_ = adap_update*model.coef_ + (1-adap_update)*coefs[idx-1, :len(model.coef_)]

        # Predict
        if cntr == n+1:
            print('Final Estimation, No Predictions')
            # pass
        elif end_train == n:
            X_test = X
            preds = model.predict(X_test)
            results = preds
        else:
            pred_cntr = cntr + step if cntr + step + 1 <= n else n+1


            X_test = X.iloc[cntr:pred_cntr,:]
            preds = model.predict(X_test)
            results[cntr-end_train:pred_cntr-end_train] = preds

        # Save Coefficients

        coefs[idx, :len(model.coef_)] = model.coef_
        if hasattr(model, 'intercept_') and model.intercept_ is not None:
            coefs[idx, -1] = model.intercept_
        elif model.coef_.shape[0] == X.shape[1]:
            coefs[idx, -1] = 0

        if len(coef_dates) != coefs.shape[0]:
            coef_dates.append(X_train.index[-1])
        idx += 1

    return results, coefs, coef_dates



def tune_model(model_name, params, X, y, config) -> dict:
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
    store_tuning_results(grid_search, model_name, config)

    return grid_search.best_params_, '_tuned'


'''
Store Information:
- Store base model predictions
- Store coefficients and combination predictions
- Store tuning results
- Store errors
'''
def store_base_predictions(df, config, i, end_train):
    if end_train == df.shape[0]: 
        pred_df = df
    else:
        pred_df = df[end_train:]
    path =config['final_output']
    if not os.path.exists(path): os.makedirs(path)
    res_path = os.path.join(path, 'results')
    if not os.path.exists(res_path): os.makedirs(res_path)
    print('-'*50, '\n', '-'*50, '\n', f'Storing base model results for {i}...')
    
    pred_df.reset_index().to_csv(os.path.join(res_path, f"{i}_base.csv"), index=False)
    print(pred_df.head())
    print('-'*50, '\n', 'Results stored for: base model')
    print(f'Base results saved to {path}{i-1}_base_results.csv')
    base_models = pred_df.drop(config['target'], axis=1)
    _, _, base_errors_sum = apply_and_summarize_metrics(base_models, pred_df[config['target']], base_models.columns, 0)
    return base_errors_sum

def store_coefs_results(coefs, results, preds, config, coef_dates, results_dates, df, i, target):
    cols = list(df.columns)
    cols.remove(config.get('target', 'BQ'))


    cols = list(cols)
    cols.append('intercept')
    print('-'*50, '\n', '-'*50, '\n', f'Columns: {cols}')


    # Store Results
    path = config['final_output']
    if not os.path.exists(path): os.makedirs(path)

    coef_path = os.path.join(path, 'coefs')
    res_path = os.path.join(path, "results")
    errors_path = os.path.join(path, "errors")
    preds_path = os.path.join(path, "predictions")
    if not os.path.exists(res_path): os.makedirs(res_path)
    if not os.path.exists(coef_path): os.makedirs(coef_path)
    if not os.path.exists(errors_path): os.makedirs(errors_path)
    if not os.path.exists(preds_path): os.makedirs(preds_path)

    if preds != {}:
        n_preds = preds[list(preds.keys())[0]].shape[0]
        preds_dates = df.iloc[-n_preds:, :].index
        preds_path = os.path.join(path, "predictions")
        if not os.path.exists(preds_path): os.makedirs(preds_path)
    
    errors_combined = []
    errors_summaries_list = []
    for k in results.keys():
        k = list(k.keys())[0] if type(k) == dict else k
        # Store Coefficients
        coefs_df = pd.DataFrame(coefs[k], columns=cols)
        coefs_df['date'] = coef_dates
        coefs_df.to_csv(f'{coef_path}/{i}_{k}_coefs.csv', index=False)
        
        print('-'*50, '\n', f'Coefs stored for: {k}, {coefs_df.shape}')
        print(coefs_df.head())
        print(f'{k} coefs saved to {coef_path}/{i}_{k}_coefs.csv')

        # Store Results
        res_df = pd.DataFrame(results[k], columns=['prediction'])
        res_df['date'] = results_dates
        res_df.set_index('date', inplace=True)
        # res_df = pd.concat([df.iloc[-res_df.shape[0]:, :], res_df], axis=1)
        res_df.to_csv(f'{res_path}/{i}_{k}.csv')
        print(f'Results saved to {res_path}/{i}_{k}.csv')

        # Store Predictions
        if preds != {}:
            pred_df = pd.DataFrame(preds[k], columns=['prediction'])
            pred_df['date'] = preds_dates
            pred_df.set_index('date', inplace=True)
            pred_df.to_csv(f'{preds_path}/{i}_{k}_preds.csv')
            print(f'Predictions saved to {preds_path}/{i}_{k}_preds.csv')

        
        # Store Errors
        res_df.columns = [k]
        _, errors, errors_summary = apply_and_summarize_metrics(res_df, target, [k], 0)
        errors_combined.append(errors)
        # print(target.shape, res_df.shape)
        errors_summaries_list.append(errors_summary)
        # errors_summary.to_csv(f'{errors_path}/{i}_{k}_errors.csv')
    errors_sum_df = pd.concat(errors_summaries_list)

    

    
    return errors_sum_df
        

def export_html(errors_sum_df, base_errors_sum_df, config, i):
    path = config['final_output']
    errors_path = os.path.join(path, 'errors')
    errors_sum_df = pd.concat([base_errors_sum_df, errors_sum_df], axis=0)

    if os.path.isfile(f'{errors_path}/{i}_errors.csv'):
        past_errors_df = pd.read_csv(f'{errors_path}/{i}_errors.csv')
        errors_sum_df = pd.concat([past_errors_df, errors_sum_df], axis=0)
        errors_sum_df.to_csv(f'{errors_path}/{i}_errors.csv', index=False)
        print(f'Combined errors saved to {errors_path}/{i}_errors.csv')
    else:   
        errors_sum_df.to_csv(f'{errors_path}/{i}_errors.csv', index=False)
        print(f'Errors saved to {errors_path}/{i}_errors.csv')
    display_summary(errors_sum_df, drop_columns=['quantile'], outpath=f'{errors_path}')
    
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




if __name__ == '__main__':
    # python3 run_models flag config_file data_path train_ratio
    print("-"*50, "\n","-"*50, "Running models...", "-"*50, "\n")
    print(sys.argv)

    config_file = sys.argv[1]
    data_file = sys.argv[2]
    train_ratio = sys.argv[3]
    out_dir = sys.argv[4]
    name = sys.argv[5]
    train_window = sys.argv[6]
    adap_update = sys.argv[7]
    split_day = sys.argv[8]
    step = sys.argv[9]
 

    if len(sys.argv) < 2:
        print("Please provide a configuration file.")
        sys.exit(1)

    
    df, config = load_and_update_config_data(config_file, data_file, out_dir, name, train_ratio, train_window, adap_update, split_day, step)
    # print('-'*50, f'Config: {config}', '-'*50)
    #### Get config parameters
    print(f'------------------------------- Configurations ----------------------------------')
    print(f'Configurations: {config}')


    dfs = get_data_splits(df, config)
    for i, df in enumerate(dfs):
        print(f'Running for group {i}')
        run_models(i, df, config)
    print(f'-'*70)
    print(f'------------------------------- Finished ----------------------------------')
    print(f'-'*70)
    