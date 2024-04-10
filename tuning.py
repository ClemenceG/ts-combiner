from data.raw_data import Dataset
from data.utils import split_target, time_series_cv_splits
from experiment import Experiment

import importlib
import pandas as pd
import os
import joblib       # Used joblib for sklearn but depending on the model library use .pth or .h5

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV


class TuningPipeline(Experiment):

    
    def init(self):
        pass
    

    def run(self):
        print("Fetching Data ...")
        self.data = {'train': self.get_processed_data()}
        # self.data = seÉlf.split_train_test(df)

        print("Beginning Optimization")
        
        model_name = self.model_attributes['name']
        module = importlib.import_module(self.model_attributes['module'])
        model_class = getattr(module, model_name)

        model = model_class()
        print(f'Model: ',model)
        self._hparam_search(model)
       

    def _hparam_search(self, model):
    
        ts_split = time_series_cv_splits(cv=self.cross_validation['cv'], valid_days=self.cross_validation['valid_days'])
        clf = GridSearchCV(model, 
                            self.hyperparameters, 
                            n_jobs=self.execution['n_jobs'], 
                            verbose=self.execution['verbose'],
                            cv=ts_split,
                            scoring=self.cross_validation['scoring'])

        X, y = split_target(self.data['train'], self.dataset['target_column'])
        clf.fit(X, y)

        print(clf.best_score_)
        print(clf.best_params_)
        print(clf.cv_results_)

        if self.log: self._log_hparam_search(clf)
       

    def _log_hparam_search(self, clf):

        metric = self.cross_validation['scoring']

        # Save the best model
        best_model_path = os.path.join(self.model_output['path'], 'tuning', self.model_attributes['name'], 'best_model.joblib')
        os.makedirs(os.path.dirname(best_model_path), exist_ok=True)

        joblib.dump(clf.best_estimator_, best_model_path)
        print(f"Best model saved to {best_model_path}")

        # Log the GridSearchCV scores
        score_log_path = os.path.join(self.score_output['path'], 'tuning', self.model_attributes['name'],'gridsearch_scores.txt')
        os.makedirs(os.path.dirname(score_log_path), exist_ok=True)
        with open(score_log_path, 'w') as score_file:
            score_file.write(f"Best score for {metric} : {clf.best_score_}\n")
            score_file.write(f"Best parameters: {clf.best_params_}\n")

            for i, params in enumerate(clf.cv_results_['params'], 1):
                score = clf.cv_results_['mean_test_score'][i - 1]
                std = clf.cv_results_['std_test_score'][i - 1]
                score_file.write(f"{i}. Params: {params}, Score: {score} +- {std}\n")

        res = pd.DataFrame([clf.cv_results_['params'], clf.cv_results_['mean_test_score'], clf.cv_results_['std_test_score']], index=['params', metric, 'std'] ).T
        res.to_csv(score_log_path[:-4]+'.csv')
        print(f"GridSearchCV scores logged to {score_log_path}")
    
   
if __name__ == '__main__':
    
    # ARG1: config 
    tuning_pipeline = TuningPipeline()
    tuning_pipeline.read_config(config_file='config_files/tuning/ridge_tuning.yaml')
    df = tuning_pipeline.get_processed_data()
    # data_dict = tuning_pipeline.split_train_test(df)
    tuning_pipeline.run()
