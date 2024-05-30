
import numpy as np
# from sklearn.base import BaseEstimator, RegressorMixin
# from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from data.utils import read_config, read_raw_data_csv, split_train_test, split_target
import importlib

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
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA

class PCR():
    def __init__(self, n_components = 4):
        self.n_components = n_components
        # self.pca = skd.PCA(n_components)
        self.coef_ = None
    
    def fit(self, X, y):
        k = min(self.n_components, X.shape[1])
        self.pca =  PCA(k)
        self.lin = LinearRegression()

        X_transformed = self.pca.fit_transform(X.values) # centers and scales
        self.lin.fit(X_transformed, y)
        return self

        # X_centered = X - self.means_
        # # print(np.min(X_centered, axis=0))
        # # print(np.mean(X_centered, axis=0))
        # U, S, Vt = np.linalg.svd(X_centered, full_matrices=True)
        # sigma = np.zeros((n, m), dtype=float)
        # sigma[:4, :4] = np.diag(S)[:4, :4]
        # X_pca = U @ sigma
        # self.coefs_ = np.linalg.pinv(X_pca) @ y


    
    def predict(self, X):
        X_pca = self.pca.transform(X)
        return self.lin.predict(X_pca)
        # X_centered = X - self.means_
        # U, S, Vt = np.linalg.svd(X_centered, full_matrices=True)
        # sigma = np.zeros(X_centered.shape, dtype=float)
        # sigma[:4, :4] = np.diag(S)[:4, :4]
        # X_pca = U @ sigma
        # return X_pca @ self.coefs_


models = {
    "coorddescent": ("sklearn.linear_model", "LinearRegression", {'fit_intercept': [True, False]}),
    "lasso": ("sklearn.linear_model", "Lasso", {'alpha': [0.1, 0.5, 1.0]}),
    "ridge": ("sklearn.linear_model", "Ridge", {'alpha': [0.1, 0.5, 1.0]}),
    "simple_avg": ("models", "SimpleAverage", {}),
    "pcr": ("models", "PCR", {'n_components': [1, 2, 3]}),
    # Add other models as needed with their hyperparameters
}

def get_model(name):
    # Check if model is a yaml file
    if name[-5:] == ".yaml":
        model_config = read_config(name)
        name = model_config['name']
        module_name, class_name, params = models[name]
        model = getattr(importlib.import_module(module_name), class_name)
        model = model(**model_config['params']) 
    else:
        module_name, class_name, params = models[name]
        model = getattr(importlib.import_module(module_name), class_name)
        model = model()
    return name, model, params