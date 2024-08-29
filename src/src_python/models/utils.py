import numpy as np
import importlib
models = {
    "linear_reg_coorddescent": ("sklearn.linear_model","LinearRegression"),
    "lasso_sklearn": ("sklearn.linear_model","Lasso"),
    "ridge_sklearn": ("sklearn.linear_model","Ridge"),
    "simple_avg": ("models.linear_models","SimpleAverage"),
    "pcr": ("models.linear_models","PCR"),
    "svd_lr": ("models.linear_models","SVDLR"),
    "invmse": ("models.linear_models","InverseMSE"),
    "ridge": ("models.linear_models","RidgeNormalEquation"),
    "linear_reg_normal_eq": ("models.linear_models","LinearNormalEquation"),
    "decision_tree_regressor": ("sklearn.tree","DecisionTreeRegressor"),
    "ada_boost_decision_tree": ("models.non_linear_models","AdaBoostDecisionTree"),
}

grid_tuning_params = {
    'coorddescent': {'fit_intercept': [True, False]},
    'ridge': {'alpha': [0.001, 0.1, 0.001, 1, 10], 'fit_intercept': [True, False]},
    'lasso': {'alpha': [0.001, 0.1, 1, 10], 'fit_intercept': [True, False]},
    'pcr': {'n_components': [4, 5, 6, 7, 8, 9, 10], 'fit_intercept': [False]},
    'ridge': {'fit_intercept':[True, False], 'lambda_': [0.01, 0.1, 1, 10, 100, 1000]},
    'decision_tree_regressor': {'max_depth': [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]},
}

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