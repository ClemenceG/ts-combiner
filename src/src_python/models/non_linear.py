# from sklearn.base import BaseEstimator
# import numpy as np

# from sklearn.ensemble import AdaBoostRegressor
# from sklearn.tree import DecisionTreeRegressor

# class AdaBoostDecisionTree(BaseEstimator):
#     def __init__(self, max_depth, n_estimators):
#         self.max_depth = max_depth
#         self.n_estimators = n_estimators
#         pass

#     def fit(self, X, y):
#         if not(isinstance(X, np.ndarray)): X = X.values
#         rng = np.random.RandomState(1)
#         self.model = AdaBoostRegressor(
#             DecisionTreeRegressor(max_depth=self.max_depth), n_estimators=self.n_estimators, random_state=rng
#         )
#         self.model.fit(X, y)
#         return self
    
#     def predict(self, X):
#         return self.model.predict(X)
