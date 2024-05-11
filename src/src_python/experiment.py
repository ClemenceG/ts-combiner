from pandas.core.base import NoNewAttributesMixin
from pandas.io.stata import precision_loss_doc
import yaml
import importlib
import pandas as pd
import numpy as np
import joblib       # Used joblib for sklearn but depending on the model library use .pth or .h5
import os
import sys
# # sys.path.append("..")
# sys.path.append("..")

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import get_scorer
from sklearn.model_selection import learning_curve
from sklearn.base import clone


# from data.dataset import RawDataset
from data.utils import split_target, time_series_cv_splits, add_lag, read_raw_data_csv



class Experiment:
    verbose = False
    expected_attributes = [
        ("project_name", str),
        ("model", dict),
        ("hyperparameters", dict),
        ("dataset", dict),
        ("metrics", list),
        ("execution", dict),
        ("model_output", dict),
        ("score_output", dict)
    ]

    preprocessing = None
    log = True
    metrics = None # Dictionnary(str, scorer)
    data = {'train': None, 'test':None}
    model = None
    # metrics = Dict(str,)

    
    def __init__(self):
        self.prep_pipeline = None
        self.init_features = []
        pass
    
    def set_verbose(self, new_state=True):
        self.verbose = new_state

    def _set_random_seed(self): 
        np.random.seed(self.execution['random_state'])

    def read_config(self, config_file:str) -> None:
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
            # assert isinstance(attr_value, expected_type), f"Attribute '{attr_name}' is expected to be of type {expected_type.__name__}, but got {type(attr_value).__name__}."

        self._set_config_attributes()
        
    def _set_config_attributes(self):
        self._set_random_seed()
        self.metrics = self._get_metrics()

        self.log = (self.execution['log'] > 0)

    def _get_metrics(self):
        return {m : get_scorer(m) for m in self.metrics}

    def build_preprocessing_pipeline(self):
        steps = []
        for step in self.preprocessing:
            if step == 'StandardScaler':
                steps.append(('StandardScaler', StandardScaler()))
            elif 'PCA' in step:
                pca_config = step['PCA']
                n_components = pca_config.get('n_components', 0.95)  # Default to 0.95 if not specified
                steps.append(('pca', PCA(n_components=n_components)))
            elif step == 'MinMaxScaler':
                steps.append(('MinMaxScaler', MinMaxScaler()))
            else:
                raise ValueError(f"Unknown preprocessing step: {step}")
        return Pipeline(steps)


    def get_raw_data(self, train=True) -> pd.DataFrame:
        if train: fn = self.dataset['train_path']
        else: fn = self.dataset['test_path']

        # self.ds = RawDataset(fn=fn)
        # df = self.ds.get_data()
        df = read_raw_data_csv(fn, drop_cols = ['Unnamed: 6'])
        X, y = split_target(df, self.dataset['target_column'])
           
        return X, y
    def train_flexible(self, X_train, y_test):
        self.model.fit(X_train, y_test)
        return self.model

    def predict_flexible(model,  X_test):
        predictions = model.predict(X_test)
        return predictions

    def get_data(self):
        print("Fetching Data ...")
        # Only
        X_train, y_train = self.get_raw_data(train=True)
        X_test, y_test = self.get_raw_data(train=False)

        self.data = {"train": {'X': X_train, 'y':y_train}, "test": {'X': X_test, 'y':y_test}}
        return self.data

    def set_data(self, data):
        assert data['train'] is not None, f'Data does not contain train sample. Verify preprocessing'
        if data['test'] is None: 
            print(f'Data does not contain test sample')
            data['test'] = data['train']

        self.data = data


    def train(self, data_dict=None, log=True):
        log_msg = f'-------------------------\n'
        if data_dict:
            print("Changing dataset for training")
            self.data = data_dict


        log_msg +=f'Beginning Optimization : self.project_name'


        # Initialize model with specified hyperparameters
        model_name = self.model['name']
        module = importlib.import_module(self.model['module'])
        model_class = getattr(module, model_name)
        if self.hyperparameters is None:
            self.model = model_class()
        else:
            self.model = model_class(**self.hyperparameters)
        
        print(log)
        # Dynamic model only trained for prediction
        if 'dynamic' in self.execution.keys() and self.execution['dynamic']:
            print('Dynamic Optimization: training skipped', self.project_name)
        else:
            print("Beginning Optimization :", self.project_name)
            self._train_model()

            if self.log and log:
                self._log_model()

    

    def _split_data(self, X, y, split_type):
        """Split data by days or hours."""
        # Assuming X has a datetime index
        if split_type == 'days':
            split_func = lambda x: x.index.dayofweek
        elif split_type == 'hours':
            split_func = lambda x: x.index.hour
        else:
            raise ValueError(f"Unsupported split type: {split_type}")
        
        grouped_X = X.groupby(split_func(X))
        grouped_y = y.groupby(split_func(y))
        
        return [(grouped_X.get_group(i), grouped_y.get_group(i)) for i in range(max(grouped_X.groups.keys()) + 1)]

    def _train_model(self):
        if self.dataset['lag_hours'] == 24:
            self.data['train']['X'], self.data['train']['y'] = add_lag(self.data['train']['X'], self.data['train']['y'], self.dataset['lag_hours'])

        X, y = self.data['train']['X'], self.data['train']['y']
        # X, y = self.add_previous_labels_as_features(X, y, 7)

        if 'split' in self.execution:
            self.models = {}  # Dictionary to store trained models for each split
            self.prep_pipelines = {}
            splits = self._split_data(X, y, self.execution['split'])
            for i, (X_split, y_split) in enumerate(splits):
                # print(X_split.index)
                if self.preprocessing is not None:
                    prep_pipeline = self.build_preprocessing_pipeline()
                    X_split = pd.DataFrame(prep_pipeline.fit_transform(X_split), columns=X_split.columns, index=X_split.index)
                    self.prep_pipelines[f"{self.execution['split']}_{i}"] = prep_pipeline

                model_clone = clone(self.model)
                model_clone.fit(X_split, y_split)
                self.models[f"{self.execution['split']}_{i}"] = model_clone
                
        else:
            if self.preprocessing is not None: 
                prep_pipeline = self.build_preprocessing_pipeline()
                X = pd.DataFrame(prep_pipeline.fit_transform(X), columns=X.columns, index=X.index)
                self.prep_pipeline = prep_pipeline
            self.model.fit(X, y)  # Train a single model if no split is specified


    def _log_model(self):
        base_path = os.path.join(self.model_output['path'], self.project_name)
        
        os.makedirs(base_path, exist_ok=True)

        if 'split' in self.execution:
            coefs = []
            for  model_name in self.models.keys():
                coefs.append(self.models[model_name].coef_)
                model_output_path = model_output_path = os.path.join(base_path, f'{model_name}.joblib')
                try:
                    joblib.dump(self.model, model_output_path)
                except Exception as e:
                    raise Exception(f"Failed to save the model: {e}")
            # print(coefs)
            coefs = pd.DataFrame(coefs, columns=self.data['train']['X'].columns)
        else:
            coefs = pd.DataFrame(self.model.coef_, index=self.data['train']['X'].columns)

            # Save the best model
            model_output_path = os.path.join(base_path, 'final_model.joblib')
            # os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
            
            # print(coefs)
            try:
                joblib.dump(self.model, model_output_path)
                # coefs.to_csv(coef_output_path)
                print(f"Model successfully saved to {model_output_path}")
            except Exception as e:
                raise Exception(f"Failed to save the model: {e}")

        coef_output_path = os.path.join(base_path, 'final_coefs.csv')
        try:
            coefs.to_csv(coef_output_path)
            print(f"Model successfully saved to {coef_output_path}")
        except Exception as e:
            raise Exception(f"Failed to save the model: {e}")
 
    def _apply_preprocessing(self, X, pipeline):
        X = pd.DataFrame(pipeline.transform(X), columns=X.columns, index=X.index)
        return X

    def _add_metrics(self, metrics):
         # Calculate evaluation metrics
        if metrics is not None:  
            for m in metrics:
                self.metrics[m] = get_scorer(m) 
    
    def _calc_scores(self,model, X, y, verbose=True):
        scores = []
        disp = f''
        for m_name, scorer in self.metrics.items():
            res = scorer(model, X, y)
            scores.append(res)
            disp += f'Metrics: {m_name} \tScore: {res}\n'
        if verbose: print(disp)
        return scores
        
    def evaluate(self, 
                    X_raw:pd.DataFrame = None, 
                    y:pd.DataFrame = None, 
                    metrics=None,
                    log=True):
        # Add metrics to those indicated in YAML file
        self._add_metrics(metrics)
        print(f'-------------------------\n')
        # Get test data
        if X_raw is None or y is None:
            if 'test' in self.data:
                X_raw = self.data['test']['X']
                y = self.data['test']['y']
                if X_raw.shape[0] < 2: 
                    X_raw = self.data['train']['X']
                    y = self.data['train']['y']
                    print('Printing on Trainset... (no testset specified)')
                else:
                    print('Evaluating Testset ...')
            else:
                raise ValueError("Test data not found in self.data['test']. Please provide X and y.")
        else:
            print('Evaluating input data...')

        if self.dataset['lag_hours'] == 24: X_raw, y = add_lag(X_raw, y, self.dataset['lag_hours'])

        print(f'Initial Models :', list(X_raw.columns)) 

        # Make predictions using the trained model
        predictions = []
        if 'split' in self.execution:
            splits = self._split_data(X_raw, y, self.execution['split'])
            scores, results = {}, []

            for i, (X_split, y_split) in enumerate(splits):
                prep_pipeline = None
                if self.preprocessing is not None: 
                    prep_pipeline = self.prep_pipelines.get(f"{self.execution['split']}_{i}")
                
                
                model = self.models.get(f"{self.execution['split']}_{i}")

                model, pred, scores_split = self._final_predict(model, X_split, y_split, prep_pipeline)

                pred.columns = [i]
                
                print(pred.head())
                scores[i] = scores_split
                predictions.append(pred)

                print(f"Score for {self.execution['split']} {i}: {scores_split}")
        else:
            # Evaluate using the single trained model if no split or split_type not in execution
            self.model, pred, scores = self._final_predict(self.model, X_raw, y, self.prep_pipeline)
            print(pred.head())
            pred = pd.concat([y, pred], axis=1)            
 
        pred[X_raw.columns] = X_raw
        scores = pd.DataFrame(scores, index=self.metrics.keys())
        
        if log and self.log: self._log_evaluation(scores, pred)

        return scores, pred

    def _final_predict(self, model, X_raw, y, prep_pipeline):
        print('Prediction for ', self.project_name)
        
        # Dynamic model only trained for prediction
        if 'dynamic' in self.execution.keys() and self.execution['dynamic']:
            print('Starting iterative training prediction...')
            train_start = self.data['train']['X'].index[0]
            train_end = self.data['train']['X'].index[-1]

            # Assuming consecutive data
            X_tot, y_tot = pd.concat([self.data['train']['X'], X_raw]), pd.concat([self.data['train']['y'], y])

            indices_at_2pm = X_raw.between_time('14:00', '14:00').index
            predictions = []
            train_end = 0
            for i in range(len(indices_at_2pm)):
                prep_pipeline = None
                idx = indices_at_2pm[i]
                train_end = (idx - pd.Timedelta(days=1)).replace(hour=23, minute=59, second=59)

                X_train = X_tot.loc[train_start:train_end, :]
                y_train = y_tot.loc[train_start:train_end]
                
                if i == len(indices_at_2pm)-1:
                    next_idx = X_raw.index[-1]
                else:
                    next_idx = indices_at_2pm[i+1].replace(hour=23, minute=59, second=59) - pd.Timedelta(days=1)



                # print(idx)
                # print(train_end)
                # print(next_idx)
                
                X_test = X_tot.loc[train_end:next_idx]
                y_test = y_tot.loc[train_end:next_idx]
                

                prep_pipeline = None
                if self.preprocessing is not None:
                    prep_pipeline = self.build_preprocessing_pipeline()
                    X_train = pd.DataFrame(prep_pipeline.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
                    X_test = self._apply_preprocessing(X_test, prep_pipeline)
                
                model_clone = clone(model)
                model_clone.fit(X_train, y_train)
                prediction = model_clone.predict(X_test)
                # print(X_test.shape)
                # print(X_train.shape)
                # print(y_train.shape)
                predictions = prediction
                print(y_test.shape)
                scores = self._calc_scores(model_clone, X_test, y_test, False)
                print(f'Scores for {idx}: {scores}')
                model =  model_clone
            pred = pd.DataFrame(predictions, index=X_raw[train_end:].index)
            pred.columns = [self.project_name]

            # pred = pd.concat([y[train_end:], predictions], axis=1)
        else:
            if prep_pipeline is not None: 
                X = self._apply_preprocessing(X_raw, prep_pipeline)
            
                predictions = model.predict(X)
                scores = self._calc_scores(model, X, y)
            else:
                predictions = model.predict(X_raw)
                scores = self._calc_scores(model, X_raw, y)
            pred = pd.DataFrame(predictions, index=X_raw.index)
            pred.columns = [self.project_name]
            
            pred[X_raw.columns] = X_raw
            pred = pd.concat([y, pred], axis=1)

        return model, pred, scores

    def _log_evaluation(self, scores, predictions):
        fp = os.path.join(self.score_output['path'], self.project_name, 'test_scores.csv')
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        scores.to_csv(fp)
        print('Scores stored in :',fp)

        fp = os.path.join(self.score_output['path'], self.project_name, 'test_results.csv')
        predictions.to_csv(fp)
        print('Predictions stored in :',fp)
        # return pred



if __name__ == '__main__':
    # print(os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) == 2:
        config_file = sys.argv[1]
        print("Training Model using config file :", config_file)
    else:
        print("Specify Config file")
    # ARG1: config 
    experiment = Experiment()
    experiment.read_config(config_file)
    experiment.get_data()
    # data_dict = tuning_pipeline.split_train_test(df)
    experiment.train()
    experiment.evaluate()