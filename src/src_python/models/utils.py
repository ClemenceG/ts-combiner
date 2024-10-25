import numpy as np
import importlib
models = {
    "Linear Regression (Coord. Descent)": ("sklearn.linear_model","LinearRegression"),
    "Lasso (Coord. Descent)": ("sklearn.linear_model","Lasso"),
    "Ridge (Coord. Descent)": ("sklearn.linear_model","Ridge"),
    "Uniform Weights": ("src_python.models.linear_models","UniformWeights"),
    "PCA + Regression": ("src_python.models.linear_models","PCR"),
    "SVD + OLS": ("src_python.models.linear_models","SVDLR"),
    "Inverse MSE": ("src_python.models.linear_models","InverseMSE"),
    "Ridge Regression": ("src_python.models.linear_models","RidgeNormalEquation"),
    "OLS": ("src_python.models.linear_models","LinearNormalEquation"),
    "decision_tree_regressor": ("sklearn.tree","DecisionTreeRegressor"),
    "ada_boost_decision_tree": ("src_python.models.non_linear_models","AdaBoostDecisionTree"),
    "Outperformance": ("src_python.models.linear_models","Outperformance"),
    "Min Variance Correlated": ("src_python.models.linear_models","MVLUE"),
    "Min Variance Uncorrelated": ("src_python.models.linear_models","MVLUENoCorrelation"),
}

grid_tuning_params = {
    'coorddescent': {'fit_intercept': [True, False]},
    'ridge': {'alpha': [0.001, 0.1, 0.001, 1, 10], 'fit_intercept': [True, False]},
    'lasso': {'alpha': [0.001, 0.1, 1, 10], 'fit_intercept': [True, False]},
    "PCA + Regression": {'n_components': [4, 5, 6, 7, 8, 9, 10], 'fit_intercept': [False]},
    "Ridge Regression": {'fit_intercept':[True, False], 'lambda_': [0.01, 0.1, 0.4, 0.5, 0.6, 0.65, 1, 10, 100, 1000]},
    'decision_tree_regressor': {'max_depth': [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]},
}

def get_model_attrbs(name):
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

        model_class = get_model(model_name)
        return run_name, model_class, params

def get_tuning_params(model_name):
    return grid_tuning_params[model_name] if model_name in grid_tuning_params else {}

def get_weighting(lambda_, n):
    assert 0 < lambda_ <= 1.0, "Lambda must be between 0 and 1.0"
    w = np.power(np.full(n, lambda_), np.arange(n, 0, -1)) 
    return w

def get_model(name):
    module_name, class_name = models[name]
    model = getattr(importlib.import_module(module_name), class_name)
    return model

names_meta = {
        'invmse': 'Inverse MSE',
        'lasso': 'Lasso',
        'ridge': 'Ridge',
        'backslash': 'OLS (Backslash)',
        'coorddescent': 'OLS',
        'simple_avg': 'Simple Average',
        'cholesky': 'OLS',
        'qr_decomposition': 'OLS (QR Decomp.)', # QR Decomposition
        'linear_constrained': 'Constrained Model',
        'ch': 'CM1 - Canonical Model',
        'p': 'PUISCLIM - Canonical Model',
        'y': 'Y - AI Canonical Model',
        'pcr': 'PCA + OLS',
        'lasso_sklearn': 'Lasso Sklearn',
        'ridge_sklearn': 'Ridge Sklearn',
        'linear_constrained_highs': 'Constrained Model (Sum=1, Positive)',
        'linear_constrained': 'Constrained Model (Sum=1, Positive)',
        'lin_constrained_highs': 'Constrained Model (Sum=1, Positive)',
        'mse_sum_positive': 'Linear Constrained (Sum=1, Positive)',
        'mse_positive': 'Linear Constrained (Positive)',
        'glm': 'OLS (lm)'
    }
    
    
def convert_model_name(name):
    if name in names_meta:
        return names_meta[name]
    return name

def convert_model_names(name):
    if 'error' in name:
        name_split = name.split('_')
        

        for i in range(len(name_split)-1, 0, -1):
            joined_name = '_'.join(name_split[:i])
            if joined_name[0] == 'm' and name[1:].isdigit():
                return f'AI Model {name[1:]}'
            if joined_name[-9:] == 'intercept':
                return f'{convert_model_name(name[:-9])} + Intercept'
            if joined_name in names_meta:
                return convert_model_name(joined_name)
    if len(name.split('_')) > 4:
        name_split = name.split('_')
        for i in range(1, len(name_split)):
            joined_name = '_'.join(name_split[-i:])
            run_name = '_'.join(name_split[:-i])
            if joined_name[0] == 'm' and joined_name[1:].isdigit():
                return f'Run: {run_name}; AI Model {joined_name[1:]}'
            if joined_name[-9:] == 'intercept':
                return f'Run: {run_name}; {convert_model_name(joined_name[:-9])} + Intercept'
            if joined_name in names_meta:
                return f'Run: {run_name}; {convert_model_name(joined_name)}'
    
    if name[0] == 'm' and name[1:].isdigit():
        return f'AI Model {name[1:]}'
    if name[-9:] == 'intercept':
        return f'{convert_model_name(name[:-9])} + Intercept'
    if name in names_meta:
        return names_meta[name]
    return name