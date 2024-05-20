
import numpy as np
# from sklearn.base import BaseEstimator, RegressorMixin
# from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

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
