from pandas.core import base
import yaml
import importlib
import pandas as pd
import numpy as np
import joblib       # Used joblib for sklearn but depending on the model library use .pth or .h5
import os
import sys

# from data.dataset import Dataset
from data.utils import split_target, time_series_cv_splits, add_lag
from experiment import Experiment



class Combined_Experiment:
    expected_attributes = [
        ("config_files", list),
        ("same_dataset", bool),
        ("model_output", dict),
        ("score_output", dict),
        ("name", str),
        ("execution", dict)
    ]
   

    def __init__(self):
        self.same_dataset = True
        self.config_list = []
        self.data = None
        self.experiments = {} # List of Experiment Types
        # self.experiment_names = []
        pass
    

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
            assert isinstance(attr_value, expected_type), f"Attribute '{attr_name}' is expected to be of type {expected_type.__name__}, but got {type(attr_value).__name__}."
        self.log = (self.execution['log'] > 0)

    def init_experiments(self, data_dict):
        # Initialize each experiment in the list
        self.data = data_dict
        for model_config in self.config_files:
            exp = self._get_experiment(model_config)
            exp_name = exp.project_name
            self.experiments[exp_name] = exp


    def _get_experiment(self, config_fn):
        experiment = Experiment()
        experiment.read_config(config_fn)
        if self.data is None:
            print("Data not specified...")
            data = experiment.get_data()
            self.data = data
        elif self.same_dataset:
            experiment.set_data(self.data)
        else:
            experiment.get_data()
        
        return experiment


    def train_all(self):
        if self.train_window == 0:
            [experiment.train() for experiment in self.experiments.values()]
        else:
            self.online_train()

    def online_train(self):
        X, y = self.split_target(self.data)

# models = [Symbol(model) for model in config[:models]]
# @show tot_iters = div(size(X,1)-end_train, config[:step])
# @show tot_preds = size(X,1)-end_train
# coefs = Dict(k => Array{Float64}(undef, tot_iters+1,  size(X, 2)) for k in models)
# results = Dict(k => Vector{Float64}() for k in models)
# @info "Training Models: starting at $(end_train) out of $(size(X, 1))"
# for model_name in config[:models]
#     model_name = Symbol(model_name)
#     model_fn = model_functions[model_name]
#     cntr = end_train

#     println("Model: ", model_name)
#     while cntr < size(X, 1)
#         if mod(cntr, 1) == 0
#             println("Iteration: ", cntr)
#         end
#         # @show typeof(coefs[model_name][1])
#         curr_coefs = model_fn(X[cntr-config[:train_window]:cntr, :], y[cntr-config[:train_window]:cntr])
#         coefs[model_name][div(cntr-end_train,config[:step])+1, :] .=  curr_coefs

        
#         pred_cntr = if cntr + config[:step] > size(X, 1)
#             size(X, 1)
#         else 
#             cntr + config[:step]
#         end

#         if !isfinite(sum(curr_coefs))
#             print("Model: ", model_name, " is not finite at iteration: ", cntr)
#             print("Curr_coefs: ", curr_coefs)
#             curr_preds = Vector{Float64}(undef, pred_cntr-cntr+1)
#         else
#             curr_preds = predict(curr_coefs, X[cntr+1:pred_cntr, :])
#         end
#         append!(results[model_name], curr_preds)
#         cntr += config[:step]
#     end
#     @show size(results[model_name])
#     @show size(coefs[model_name])

# end
    def evaluate_all(self, X:pd.DataFrame = None, y:pd.DataFrame = None):
        # If X, y are none, uses set test data
        evaluations = [exp.evaluate(X, y, log=False) for exp in self.experiments.values()]
        coefs = {exp_name: exp.model.coef_ for exp_name, exp in self.experiments.items()}
        scores, preds = zip(*evaluations)

        # labels = {}
        # if X is not None:
        #     for name, exp in self.experiments.items():
        #         if exp.dataset['lag_hours'] == 24: label = add_lag(X,y, exp.dataset['lag_hours'])[1]
        #         else: label = y
        #         labels[f'{name}_{self.target_column}'] = label
        # else:
        #     for name, exp in self.experiments.items():
        #         if exp.dataset['lag_hours'] == 24: 
        #             _, label = add_lag(exp.data['test']['X'], exp.data['test']['y'], exp.dataset['lag_hours'])
        #             self.same_dataset = False
        #             # print('label', label)
        #         else: label = exp.data['test']['y']
        #         labels[f'{name}_{self.target_column}'] = label
       
        # Convert lists of scores and predictions to DataFrames
        clean_pred = []
        for pred_df, model_name in zip(preds, self.experiments.keys()):
            # print(pred_df)
            clean_pred.append(pred_df[model_name])
            # clean_pred.append(pred_df[model_name].reset_index().rename(columns={pred_df.index.name:model_name+'_date'}))


        preds_df = pd.concat(clean_pred, axis=1)
        if X is None:
            X_test, y_test = self.data['test']['X'], self.data['test']['y'] 
            if X_test.shape[0] < 2: 
                    X_test = self.data['train']['X']
                    y = self.data['train']['y']
                    print('Concatenating with train...')
            preds_df = pd.concat([X_test.reset_index(drop=False), y_test.reset_index(drop=True), preds_df.reset_index(drop=True)], axis=1)
            coef_df = pd.DataFrame.from_dict(coefs, orient='index', columns=X_test.columns)
        else:
            preds_df = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True), preds_df.reset_index(drop=True)], axis=1)
            coef_df = pd.DataFrame.from_dict(coefs, orient='index', columns=X.columns)
        # else:
        #     y_test = pd.DataFrame.from_dict(labels)
        #     X_test = self.data['test']['X']
        #     preds_df = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True), preds_df.reset_index(drop=True)], axis=1)      

        print('-------------------------\nFinal format : \n', preds_df.head())
        if self.log:
            base_fp = os.path.join(self.score_output['path'], self.name)
            base_model_fp = os.path.join(self.model_output['path'], self.name)
            os.makedirs(self.score_output['path'], exist_ok=True)

            # Save scores DataFrame
            scores_fp = os.path.join(base_fp, 'test_scores.csv')
            # scores_df.to_csv(scores_fp)
            # print(scores_fp)
            # If the same dataset is used across experiments, add test features to predictions
           
            # Save coefficients:
            coef_df = coef_df.T
            coef_df.reset_index(inplace=True, names="mod_names")
            coef_fp = base_model_fp + '.csv'
            coef_df.to_csv(coef_fp)
            print(f'Coefficients saved to {coef_fp}')
            print(coef_df)

            # Save predictions DataFrame
            # preds_fp = os.path.join(base_fp, self.execution['test_res_fn'])
            preds_fp = base_fp + '.csv'
            preds_df.to_csv(preds_fp)
            print(f'Predictions saved to {preds_fp}')
        
        # return scores_df, preds_df
        return preds_df

        

if __name__ == '__main__':
    # print(os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) == 2:
        config_file = sys.argv[1]
        print("Training Model using config file :", config_file)
    else:
        print("Specify Config file")
    comb_exp = Combined_Experiment()
    comb_exp.read_config(config_file)
    comb_exp.init_experiments()
    # comb_exp.get_data()
    # data_dict = tuning_pipeline.split_train_test(df)
    comb_exp.train_all()
    comb_exp.evaluate_all()
    # ARG1: config 
    