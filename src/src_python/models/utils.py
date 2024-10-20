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