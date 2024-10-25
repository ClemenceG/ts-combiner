
import numpy as np
# from sklearn.base import BaseEstimator, RegressorMixin
# from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
# from src.src_python.data_utils import read_config, read_raw_data_csv, split_train_test, split_target
# import importlib
import os
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator

### Uniform Weights ###
class UniformWeights():
    def __init__(self):
        self.coef_ = None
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
    


from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.decomposition import PCA

### InverseMSE ###
class InverseMSE(BaseEstimator):
    def __init__(self, lambda_=1.0):
        self.coef_ = None
        self.lambda_ = lambda_
        pass

    def fit(self, X, y):
        mse = np.sum((X.values.T - y.values)**2, axis=1)
        inv_mse = (1 /mse) ** self.lambda_
        self.coef_ = inv_mse / np.sum(inv_mse)
        return
    
    def predict(self, X):
        return X.values @ self.coef_
    


### Bunn's Outperformance Method ###
class Outperformance:
    def __init__(self, prior_weight=None):
        self.prior_weight = prior_weight
        self.weights = None
        self.outperformance_counts = None
    
    def fit(self, X, y):
        n_models = X.shape[1]
        if self.prior_weight is None:
            self.prior_weight = np.ones(n_models)

        self.outperformance_counts = np.zeros(n_models)
        errors = np.abs(X.sub(y, axis = 0)).values
         
        for i in range(len(y)):
            best_model = np.argmin(errors[i,:])
            # best_model = np.argmin(errors)
            self.outperformance_counts[best_model] += 1
        
        # Dirichlet posterior mean for weights
        self.coef_ = (self.prior_weight + self.outperformance_counts) / (np.sum(self.prior_weight + self.outperformance_counts))


    def predict(self, X):
        return np.dot(X, self.coef_)


### MVLUE ###
class MVLUE:
    def __init__(self):
        self.coef_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        _, m  = X.shape

        errors = X.sub(y, axis=0).values
        covariance_matrix = np.cov(errors, rowvar=False)

        E = np.ones(m)
        S_inv = np.linalg.inv(covariance_matrix)

        self.coef_ = np.dot(S_inv, E) / np.dot(np.dot(E.T, S_inv), E)

    def predict(self, X: np.ndarray):
        return np.dot(X, self.coef_)

class MVLUENoCorrelation:
    """
    If no correlation is assumed, weight it inverse error variance, normalization
    """
    def __init__(self):
        self.coef_ = None

    def fit(self, X, y):
        errors = X.sub(y, axis=0).values

        S_diag = np.var(errors, axis=0, ddof=1)

        inv_variances = 1 / S_diag
        self.coef_ = inv_variances / np.sum(inv_variances)

    def predict(self, X):
        # if self.coef_ is None:
        #     raise ValueError("The model is not fitted yet. Call 'fit' before 'predict'.")
        return np.dot(X, self.coef_)


##### REGRESSION METHODS #####<

## Ridge Normal Equation ##
class RobustScaler():
    def __init__(self):
        self.med = None
        self.IQR = None
    
    def fit(self, X):
        Q_1 = np.percentile(X, 25, axis=0)
        Q_3 = np.percentile(X, 75, axis=0)
        self.IQR = Q_3 - Q_1
        self.med = np.median(X, axis=0)
        return self
    
    def transform(self, X):
        return np.nan_to_num((X - self.med) / self.IQR)
    
    def inverse_transform(self, X):
        return X * self.IQR + self.med
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

class RidgeNormalEquation(BaseEstimator):
    def __init__(self, lambda_=0.0, fit_intercept=True, scale=True):
            self.coef_ = None
            self.lambda_ = lambda_
            self.fit_intercept = fit_intercept
            if self.lambda_ == 0.0: self.scale = False
            else: self.scale = scale


    def fit(self, X, y):
        _, M = X.shape

        # if self.lambda_ != 0.0:
        if self.scale:
            self.scaler = RobustScaler().fit(X)
            X = self.scaler.transform(X)
            # self.y_scaler = RobustScaler().fit(y)
            # y = self.y_scaler.transform(y)

        reg = np.identity(M)
        if not(self.fit_intercept): 
            X = np.column_stack((X, np.ones(X.shape[0])))
            reg= np.identity(M+1)
            reg[-1,-1] = 0
        else:
            reg= np.identity(M)

        
        cov = np.dot(X.T, X) + self.lambda_*reg
        try:    
            cov_inv = np.linalg.inv(cov)
        except:
            print('Singular matrix')
            cov_inv = np.linalg.pinv(cov)

        self.coef_ = np.dot(cov_inv, np.dot(X.T, y))
        if self.scale:
            print(self.scaler.med, ' ', self.scaler.IQR, ' ', (self.scaler.med / self.scaler.IQR))
            self.coef_[-1] = self.coef_[-1] - (self.scaler.med / self.scaler.IQR)  @ self.coef_[:-1]
            print(self.scaler.IQR)
            self.coef_[:-1] = self.coef_[:-1] / self.scaler.IQR
            self.coef_[:-1] = np.nan_to_num(self.coef_[:-1])

        return self.coef_

    def predict(self, X):
            if not(self.fit_intercept):
                X = np.column_stack((X, np.ones(X.shape[0])))
            return np.dot(np.array(X),self.coef_)
  

## OLS Normal Equation ##
class LinearNormalEquation(BaseEstimator):
    def __init__(self, fit_intercept=True):
        self.fit_intercept = fit_intercept
        self.coef_ = None
    
    def fit(self, X, y):
        if not(self.fit_intercept):
            X = np.column_stack((X, np.ones(X.shape[0])))
        # self.coef_ = np.linalg.pinv(X) @ y
        X_t = X.T
        self.coef_ = np.dot(np.linalg.inv(np.dot(X_t, X)),  np.dot(X.T, y))
        return self
    
    def predict(self, X):
        if not(self.fit_intercept):
            X = np.column_stack((X, np.ones(X.shape[0])))
        return np.dot(np.array(X),self.coef_)


## PCA + Regression ##   
class PCR(BaseEstimator):
    def __init__(self, n_components = 4, fit_intercept=False, lambda_=1.0, lasso=False, ridge=False):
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
            self.lin = RidgeNormalEquation(fit_intercept=self.fit_intercept)
        else:
            self.lin = LinearNormalEquation(fit_intercept=self.fit_intercept)

        self.lin.fit(X_transformed, y)

        self.mean = np.mean(X, axis=0)
        if self.fit_intercept:
            self.coef_ = pca_components.T @ self.lin.coef_
            self.intercept_ = 0
        else:
            self.coef_ = pca_components.T @ self.lin.coef_[:-1]
            self.intercept_ = self.lin.coef_[-1]
        return self

    
    def predict(self, X):
        X_centered = X - self.mean
        return X_centered @ self.coef_ + self.intercept_
    
    def plot(self, path='output/pcr_variance.png'):
        os.makedirs(os.path.dirname(path), exist_ok=True)

        self.pca.explained_variance_ratio_.cumsum()
        plt.plot(self.pca.explained_variance_ratio_.cumsum())
        plt.plot(0.999*np.ones(len(self.pca.explained_variance_ratio_)),'k--')
        plt.xlabel("Principal Component #")
        plt.ylabel("% Variance explained")
        plt.title("Variance Explained vs Principal Components")
        plt.savefig(path)


    
class SVDLR():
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
    

