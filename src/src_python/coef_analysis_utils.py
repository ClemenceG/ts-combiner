import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from .prediction_parsing import get_nb_splits
import os



def load_coefs_multiple_exp(folder_names:list, dir:str, base_models:list) -> dict:
    """
    Args:
        folder_names: list of folder names of experiments
        dir: path to these
        base_models: list of names of base models

    Returns:
        dictionary : Key is each foldername, value is the dictionary of each ensemble models and their coefs 
        c.f. load_coefs_one_exp
    """
    coef_dict = {}

    for name in folder_names:

        folder_path = os.path.join(dir, name)
        
        if 'error'in name or 'summary' in name or len(name.split('.')[-1]) <= 5: 
            print('Skipping ', name)
            continue                # QUICK FIX
        nb_splits = get_nb_splits(folder_path)

        print('Loading Coefficients from ', folder_path, '...')
        print('Nb of splits:', nb_splits)
        try:
            curr_path = os.path.join(folder_path, 'coefs')
        except:
            print('No coefs folder found', folder_path)
            continue
        if not os.path.exists(curr_path):
            print('No coefs folder found', folder_path)
            continue
        coef_dict[name] = load_coefs_one_exp(curr_path, base_models)
    return coef_dict



def load_coefs_one_exp(folder_path:str, base_models:list) -> dict:
    """
        
            folder_path: string with folder containing csv files with coefs
            base_models: list of names of base models

        Returns:
            dictionary: Keys: Names of Ensemble Models, Values: DataFrame with coefficients
    """
    coef_dict = {}
    
    for coef_file in os.listdir(folder_path):
        if not coef_file.endswith('.csv'): continue

        model= coef_file
        
        if model in ['python', 'julia']:
            continue

        if model not in coef_dict.keys():
            coef_dict[model] = []
            # print('Model:', model)  
        coef_path = os.path.join(folder_path, coef_file)
        
        df = pd.read_csv(os.path.join(folder_path,coef_file))

        df.date = pd.to_datetime(df.date)

        df.set_index('date', inplace=True)
        # if "Unnamed: 0" in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True, errors='ignore')
            # df.rename({"Unnamed: 0": "bias"}, axis=1, inplace=True)
            # print('Renamed Bias')
        # else:
        try:
            df.columns = base_models    
        except:
            pass
        coef_dict[model].append(df)

    coef_dict = {k: pd.concat(v, axis=0) for k,v in coef_dict.items()}

    return coef_dict

rm_split_id = lambda x: '_'.join(x.split('_')[1:])

def format_coefs(coef_dict, drop_cols=[], split_day=False):
    coefs = pd.concat(coef_dict).reset_index(level=1)
    coefs.index.name = 'Models'
    coefs.drop(drop_cols+[
    # 'Ridge Regression (1 lambda, Intercept)', 
    # 'GLM with Gaussian Link Intercept',
    # 'GLM with Gaussian Link',
    # 'Ridge Regression (075 lambda, Intercept)',
    # 'Ridge Regression (07 lambda, Intercept)',
    # 'Ridge Regression_tuned',
    # 'PCA + Regression (10, OLS, Intercept)',
    # 'PCA + Regression (4, OLS, Intercept)',
    # 'PCA + Regression_tuned',
    # 'Ridge Regression (05 lambda, Intercept)'
    ], axis=0, inplace=True, errors='ignore')
    if split_day: coefs.index = coefs.index.map(rm_split_id)
    coefs.index = coefs.index.str[:-4]  # Remove the CSV
    coefs.sort_values(by=["Models", "date"], inplace=True)
    return coefs, coefs.date.unique()





def average_coefs(coef_dict, step):
    coef_avg = {}
    for ens_model, df in coef_dict.items():
        coef_avg[ens_model] = df.mean(axis = 0)
    coef_avg = pd.DataFrame.from_dict(coef_avg)
    print(coef_avg)
    coef_avg.to_csv('coef_avg.csv')
    return coef_avg
