
import numpy as np
# from sklearn.base import BaseEstimator, RegressorMixin
# from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from data.utils import read_config, read_raw_data_csv, split_train_test, split_target
import importlib

from sklearn.base import BaseEstimator

### Simple Average ###
class SimpleAverage():
    def __init__(self):
        pass

    def fit(self, X, y):
        m = X.shape[1]
        self.coef_ = np.ones(m)
        self.coef_ /= m
        self.x_ = X
        self.y_ = y

        return self

    def predict(self, X):
        # check_is_fitted(self)
        # X = check_array(X)
        return X.values @ self.coef_
    

### PCR ###
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.decomposition import PCA


class PCR(BaseEstimator):
    def __init__(self, n_components = 4, fit_intercept=True, lambda_=1.0, lasso=False, ridge=False):
        self.n_components = n_components
        self.fit_intercept = fit_intercept
        self.lasso = lasso
        self.ridge = ridge
        self.lambda_ = lambda_

        self.intercept_ = None
        self.mean_ = None
        self.coef_ = None
        pass
    
    def fit(self, X, y):
        k = min(self.n_components, X.shape[1])

        self.pca =  PCA(k)
        X_transformed = self.pca.fit_transform(X.values) # centers and scales
        pca_components = self.pca.components_

        if self.lasso:
            self.lin = Lasso(fit_intercept=self.fit_intercept)
        elif self.ridge:
            self.lin = Ridge(fit_intercept=self.fit_intercept)
        else:
            self.lin = LinearRegression(fit_intercept=self.fit_intercept)

        self.lin.fit(X_transformed, y)

        self.mean = np.mean(X, axis=0)
        self.coef_ = pca_components.T @ self.lin.coef_
        self.intercept_ = self.lin.intercept_

        return self

    
    def predict(self, X):
        X_centered = X - self.mean
        return X_centered @ self.coef_ + self.intercept_

    
class SVD_LR():
    def __init__(self, n_components = 4, fit_intercept=True, lambda_=1.0, lasso=False, ridge=False):
        self.coef_ = None
        self.intercept_ = None
        self.n_components = n_components
        self.fit_intercept = fit_intercept
        self.lasso = lasso
        self.ridge = ridge
        self.lambda_ = lambda_
        pass


    def fit(self, X, y):
        self.n_components = min(self.n_components, X.shape[1])

        self.mean_ = np.mean(X, axis=0)
        X.values -= self.mean_

        _, _, vt = np.linalg.svd(X, full_matrices=False, compute_uv=True)
        vt = vt[:self.n_components]
        pcs = X @ vt.T

        if self.lasso:
            lin = Lasso(fit_intercept=self.fit_intercept)
        elif self.ridge:
            lin = Ridge(fit_intercept=self.fit_intercept)
        else:
            lin = LinearRegression(fit_intercept=self.fit_intercept)
        lin.fit(pcs, y)

        self.coef_ = vt.T @ lin.coef_
        self.intercept_ = lin.intercept_
        return self
    
    def predict(self, X):
        return (X - self.mean_) @ self.coef_ + self.intercept_



### Pinv ###
class Pinv():
    def __init__(self):
        self.coef_ = None
        return self
    
    def fit(self, X, y):
        self.coef_ = np.linalg.pinv(X.values) @ y
        return self
    
    def predict(self, X):
        return X.values @ self.coef_
    

models = {
    "coorddescent": ("sklearn.linear_model","LinearRegression"),
    "lasso": ("sklearn.linear_model","Lasso"),
    "ridge": ("sklearn.linear_model","Ridge"),
    "simple_avg": ("models","SimpleAverage"),
    "pcr": ("models","PCR"),
    "svd_lr": ("models","SVD_LR"),
}


grid_tuning_params = {
    'coorddescent': {'fit_intercept': [True, False]},
    'ridge': {'alpha': [0.001, 0.1, 0.001, 1, 10], 'fit_intercept': [True, False]},
    'lasso': {'alpha': [0.001, 0.1, 1, 10], 'fit_intercept': [True, False]},
    'pcr': {'n_components': [4, 5, 6, 7, 8, 9, 10], 'fit_intercept': [True, False]},
}

def get_tuning_params(model_name):
    return grid_tuning_params[model_name] if model_name in grid_tuning_params else {}

def get_weighting(lambda_, n):
    assert 0 < lambda_ <= 1.0, "Lambda must be between 0 and 1.0"
    w = np.power(np.full(n, lambda_), np.arange(n, 0, -1)) 
    return w

def get_model(name):
    # Check if model is a yaml file
    if name[-5:] == ".yaml":
        model_config = read_config(name)
        name = model_config['name']
        module_name, class_name = models[name]
        model = getattr(importlib.import_module(module_name), class_name)
    else:
        module_name, class_name = models[name]
        model = getattr(importlib.import_module(module_name), class_name)
    return model