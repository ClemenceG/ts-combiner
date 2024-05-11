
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


