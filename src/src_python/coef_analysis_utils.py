import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from res_utils import convert_model_names, get_nb_splits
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


def plot_one_experiment(coefs, path=None):
    plt.figure(figsize =(30, 10))
    plt.plot(coefs.drop('intercept', axis=1))
    # plt.plot(static_concat)
    plt.xticks(rotation=45)
    plt.ylim(-0, 0.9)
    plt.tight_layout()

    if path: plt.savefig(f'{path}_plot_coef.png')
    plt.show()


def plot_coefs_vs_time_combined(coefs, exp_name, base_models, start_idx=0, end_idx=-1, figsize=(25, 30), drop_cols=[], outpath=None):

    
    # subplot_labels = [k for k in coef_dict.keys()]
    subplot_labels = list(coefs.index.unique())


    # rm = ['GLM with Gaussian Link', 'GLM with Gaussian Link Intercept', 'PCA + Regression_tuned', 'Ridge Regression_tuned']

    for name in drop_cols:
        if name in subplot_labels: 
            print('Remvoing', name)
            subplot_labels.remove(name)
    subplot_labels = [convert_model_names(lab) for lab in subplot_labels]
    print('Plotting ', subplot_labels, '...')

    fig, axes = plt.subplots(len(subplot_labels), 1, figsize=figsize, constrained_layout=True)



    for i in range(len(subplot_labels)):
        axes[i].set_ylim(-.25, 1) 
        # axes[i].set_ylim(-0.25, .3)
        axes[i].set_title(subplot_labels[i])  
        axes[i].grid(True)  

    i = 0
    for meta in subplot_labels:
        if meta in drop_cols: continue
        print(f'Plotting {meta}...')
        if meta in ['Ridge Regression (075 lambda, Intercept)', 'Ridge Regression (07 lambda, Intercept)','Ridge Regression (05 lambda, Intercept)',
'Ridge Regression (1 lambda, Intercept)',
'Ridge Regression_tuned']:
            axes[i].set_ylim(-200, 2000)
        curr_coefs = coefs.loc[meta,:]
        dates = coefs.loc[meta, 'date'][start_idx:end_idx]

        # print(type(curr_coefs))
        for col in base_models:
            base_coefs = curr_coefs.loc[:, col]
            if np.sum(base_coefs) == 0: continue

            axes[i].plot(dates,base_coefs.values[start_idx:end_idx],  label=col)
        i += 1

    axes[-1].legend()
    axes[-1].set_xlabel('Time')
    axes[0].set_ylabel('Value')  
    # fig.suptitle(f'Model Coefficients vs. Time for {exp_name} Data')
    idx = 0
    if outpath is not None:
        while os.path.exists(f'{outpath}/coefs_{exp_name}_{idx}.png'): idx += 1
        plt.savefig(f'{outpath}/coefs_{exp_name}_{idx}.png')
    plt.show()

def plot_coefs_vs_time_each(coefs, exp_name, base_models, start_idx=0, end_idx=-1, drop_cols=[], figsize=(25, 5), outpath=None):


    subplot_labels = list(coefs.index.unique())
    # rm = ['simple_avg', 'lin_constrained_highsintercept', 'backslash', 'backslashintercept', 'backlashintercept', 'glmintercept', 'glm']

    for name in drop_cols:
        if name in subplot_labels: 
            print('Remvoing', name)
            subplot_labels.remove(name)
    subplot_labels = [convert_model_names(lab) for lab in subplot_labels]

    # fig, axes = plt.subplots(len(subplot_labels), 1, figsize=figsize, constrained_layout=True)
    for meta in subplot_labels:
        if meta in drop_cols: continue

        plt.figure(figsize=figsize)
        max_val, min_val = 0, 0
        curr_coefs = coefs.loc[meta, :]
        dates = curr_coefs.date[start_idx:end_idx]
        for base in base_models:          
            base_coefs = curr_coefs.loc[:, base].values[start_idx:end_idx]  
            plt.plot(dates, base_coefs, label=convert_model_names(base))

            if base != 'Intercept':
                max_val = max(max_val,base_coefs.max())
                min_val = min(min_val, base_coefs.min())
            # plt.set_title(f'{convert_model_names(meta)} {base}')
        
        plt.ylim(min_val -.25, max_val + .25) 
        plt.title(f'{convert_model_names(meta)} {base}')  
        plt.grid(True)  
        plt.legend()
        plt.xlabel('Time')
        plt.ylabel('Value')  
        if outpath is not None:
            while os.path.exists(f'{outpath}/coefs_{exp_name}_{meta}_{base}.png'): idx += 1
            plt.savefig(f'{outpath}/coefs_{exp_name}_{meta}_{base}.png')
        plt.show()
