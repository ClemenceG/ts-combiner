from data.raw_data import Dataset
from data.utils import split_target, time_series_cv_splits

import yaml
import importlib
import pandas as pd
import numpy as np
import joblib       # Used joblib for sklearn but depending on the model library use .pth or .h5
import os

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import get_scorer
from sklearn.model_selection import learning_curve


class Experiment:
    verbose = False
    expected_attributes = [
        ("project_name", str),
        ("model_attributes", dict),
        ("hyperparameters", dict),
        ("dataset", dict),
        ("cross_validation", dict),
        ("execution", dict),
        ("model_output", dict),
        ("score_output", dict)
    ]

    preprocessing = None
    log = True

    
    def init(self):
        pass
    
    def set_verbose(self, new_state=True):
        self.verbose = new_state

    def _set_random_seed(self): 
        np.random.seed(self.execution['random_state'])

    def read_config(self, config_file:str = 'config_files/ridge.yaml') -> None:
        with open(config_file, 'r') as file:
            config = yaml.safe_load(file)
        
        for key, value in config.items():
            setattr(self, key, value)
            
                # Assertions for each expected attribute
        for attr_name, expected_type in self.expected_attributes:
            # Check if the attribute exists
            assert hasattr(self, attr_name), f"Attribute '{attr_name}' not found in the config instance."

            # Get the attribute value
            attr_value = getattr(self, attr_name)

            # Check if the attribute value is of the expected type
            assert isinstance(attr_value, expected_type), f"Attribute '{attr_name}' is expected to be of type {expected_type.__name__}, but got {type(attr_value).__name__}."
        
        self._set_random_seed()
        self.metrics = {m : get_scorer(m) for m in self.metrics}

        self.log = (self.execution['log'] > 0)


    def build_preprocessing_pipeline(self):
        steps = []
        for step in self.preprocessing:
            if step == 'StandardScaler':
                steps.append(('scaler', StandardScaler()))
            elif 'PCA' in step:
                pca_config = step['PCA']
                n_components = pca_config.get('n_components', 0.95)  # Default to 0.95 if not specified
                steps.append(('pca', PCA(n_components=n_components)))
            else:
                raise ValueError(f"Unknown preprocessing step: {step}")
        return Pipeline(steps)


    def get_processed_data(self, train=True) -> pd.DataFrame:
        if train: fn = self.dataset['train_path']
        else: fn = self.dataset['test_path']

        self.ds = Dataset(fn=fn)
        df = self.ds.get_data()
        X_raw, y = split_target(df, self.dataset['target_column'])
        if self.preprocessing is not None:
            print(f'Beginning preprocessing : {self.preprocessing}')
            if train:
                self.prep_pipeline = self.build_preprocessing_pipeline()
                X_processed = pd.DataFrame(self.prep_pipeline.fit_transform(X_raw), columns=X_raw.columns, index=X_raw.index)
            else:
                X_processed = pd.DataFrame(self.prep_pipeline.fit(X_raw), columns=X_raw.columns, index=X_raw.index)
            df = pd.concat([X_processed, y], axis=1)
        return df


    def train(self):
        print("Fetching Data ...")
        # Only
        df_train = self.get_processed_data(train=True)
        df_test = self.get_processed_data(train=False)
        self.data = {"train": df_train, "test": df_test}

        print("Beginning Optimization")
        model_name = self.model_attributes['name']
        module = importlib.import_module(self.model_attributes['module'])
        model_class = getattr(module, model_name)
        

        self.model = model_class(**self.hyperparameters)
        should_train_once = True

        if should_train_once:
            # self._train_model(model, self.hyperparameters)
            self._train_model()

        if self.log:
            self._log_model()


    def _train_model(self):
        X, y = split_target(self.data['train'], self.dataset['target_column'])
        
        if 'pl_trainer_kwargs' in self.hyperparameters:
            # 80-20 split to monitor valid loss
            train_loss, valid_loss = self.data['train'].split_before(.80)
            self.model.fit(
                series=train_loss,
                val_series=valid_loss
            )
        else:
            self.model.fit(X, y)

    def _log_model(self):
        coefs = pd.DataFrame(self.model.coef_, index=split_target(self.data['train'])[0].columns)

        # Save the best model
        model_output_path = os.path.join(self.model_output['path'], self.model_attributes['name'], 'final_model.joblib')
        coef_output_path = os.path.join(self.model_output['path'], self.model_attributes['name'], 'final_model.csv')
        os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
        
        print(coefs)
        try:
            joblib.dump(self.model, model_output_path)
            coefs.to_csv(coef_output_path)
            print(f"Model successfully saved to {model_output_path}")
        except Exception as e:
            raise Exception(f"Failed to save the model: {e}")



    # def store_learning_curve(self):
    #     ts_split = time_series_cv_splits(cv=self.cross_validation['cv'], valid_days=self.cross_validation['valid_days'])
    #     X, y =split_target(self.data['train'])
    #     train_sizes, train_scores, valid_scores = learning_curve(self.model, X, y, train_sizes=[.7, .8, .9], cv=ts_split, scori)
    #     print(valid_scores)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate_test(self):
        print('Evaluating Testset ...')
        X_test, y_test = split_target(self.data['test'])
        scores, pred = self.evaluate(X_test, y_test)

        if self.log:
            fp = os.path.join(self.score_output['path'], self.model_attributes['name'], 'test_scores.csv')
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            scores.to_csv(fp)
            fp = os.path.join(self.score_output['path'], self.model_attributes['name'], 'test_results.csv')
            pred.to_csv(fp)


    def evaluate(self, X, y, metrics=None):
        # Make predictions using the trained model
        predictions = self.predict(X)
        
        # Calculate evaluation metrics
        # Adjust these metrics based on your project's needs (e.g., classification vs regression)
        if metrics is not None:  
            for m in metrics:
                self.metrics[m] = get_scorer(m)
                
        
        scores = []
        disp = f''
        for m_name, scorer in self.metrics.items():
            res = scorer(self.model, X, y)
            scores.append(res)
            disp += f'Metrics: {m_name} \tScore: {res}\n'
        
        print(disp)
        pred =pd.DataFrame(predictions, index=y.index, columns=['y_hat'])

        return pd.DataFrame(scores, index=self.metrics.keys()), pd.concat([y, pred], axis=1)

    

if __name__ == '__main__':
    
    # ARG1: config 
    tuning_pipeline = Experiment()
    tuning_pipeline.read_config()
    df = tuning_pipeline.get_processed_data()
    # data_dict = tuning_pipeline.split_train_test(df)
    tuning_pipeline.train()
    tuning_pipeline.evaluate_test()
    # tuning_pipeline.store_learning_curve()