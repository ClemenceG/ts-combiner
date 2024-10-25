import pandas as pd
import os
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
import sys
import yaml

from .data_parser import PredictionParser

class ConfigParser:
    def read_config(config_file:str) -> dict:
        with open(config_file, 'r') as file:
            config = yaml.safe_load(file)
        return config

    def load_and_update_config_data(config_file, train_file='', output_path='', name='', 
                                    train_ratio='', train_window='', adap_update='', split_day='', step=''):
        
        if not(train_file == None or train_file == ''):
            print(f'Data file provided: {train_file}')   
            print(f'Config file provided: {config_file}')    
            config = ConfigParser.read_config(config_file)
            config['data']['train_file'] = train_file
            
        elif (config_file == None or config_file == ''):
            print("Specify accessible data file")
            print(f'{sys.argv[1]} not found')
            sys.exit(1)
        else:
            print(f'Config file provided: {config_file}')    
            config = ConfigParser.read_config(config_file)
        
        ## Read Config file
        input_vars = {'output_path': (str, output_path), 
                        'name': (str, name),
                        'train_ratio': (float, train_ratio),
                        'train_window': (int, train_window),
                        'adap_update': (float, adap_update),
                        'split_day': (str, split_day),
                        'step': (int, step)}

        ## Update Config file with Command Line Arguments
        for key, (settype, value) in input_vars.items():
            if value != None and value != '':
                if key == 'split_day' and value == 'peak':
                    config[key] = value
                elif key == 'split_day':
                    try: 
                        split_day = int(split_day)
                    except: 
                        print('Invalid split_day value. Defaulting to 1')
                        split_day = -1
                    config[key] = split_day
                elif key == 'name' and len(value) >4 and value[-4:] == '.csv':
                    config[key] = value[:-4]
                else:
                    config[key] = settype(value)

        ## Load Data
        config['target'] = config['target'] if 'target' in config.keys() else 'BQ'
        df = PredictionParser.for_input(config, train_file)  # Load data and update config file

        config['split_str'] = str(config['train_ratio']) if config['train_ratio'] < 1 and config['train_ratio'] > 0 else str(int(config['train_ratio']))
        new_folder = config['name']+"_"+config['split_str']+"_"+str(config['train_window'])+"_"+str(config['step'])+"_"+str(config['split_day'])+"/"
        config['final_output'] = os.path.join(config['output_path'], new_folder)
        if config['python_models'] == None or len(config['python_models']) == 0:
            raise Exception('No model specified in config file')

        return df, config




class TimeSeriesDataProcessing:
    """
    Abstract Class to Deal with Data Processing for Training and Testing
    """
    def split_target(df, target='BQ'):
        assert df is not None, "DataFrame is None."
        assert target in df.columns, f"'{target}' column is not present in the DataFrame."

        X = df.drop(columns=[target])  # Features DataFrame
        
        if 'timestamp' in X.columns: X = X.drop('timestamp', axis=1)
        if 'date' in X.columns: X = X.drop('date', axis=1)
        
        y = df[target]  # Target Series
        
        assert X.shape[0] == y.shape[0], f'Shape mismatch: X:{X.shape[1]}, y:{y.shape[0]}'
        
        return X, y

    def split_train_test(df: pd.DataFrame, train_ratio, store=False, fp='') -> dict:
        """
        Returns: data_dict = {'train: train_df, test: test_df}
        """
        N, _ = df.shape
        train_days = N * train_ratio // 24
        train_size = int(train_days * 24)

        train, test = df.iloc[:train_size], df.iloc[train_size:]

        log = f'Train size: \t{train.shape} \nTest size: \t{test.shape}\n'

        if store:
            os.makedirs(fp, exist_ok=True)
            train_fn = os.path.join(fp, 'train_data.csv')
            test_fn = os.path.join(fp, 'test_data.csv')

            train.to_csv(train_fn)
            test.to_csv(test_fn)
            log+=f'Train data saved to {train_fn}\nTest data saved to {test_fn}\n'

        log += f'-------------------------\n'
        log += f'-------------------------\n'
        log += f'-------------------------\n'
        print(log)

        return {"train": train, "test": test}
        
    def get_data_splits(df, config):
        if 'split_day' in config.keys():
            if isinstance(config['split_day'], int) and config['split_day'] > 0:
                print('Splitting data into', config['split_day'], 'groups')
                group_hr = df.index.hour.astype(int) // int(config['split_day'])
                dfs = [df[group_hr == i] for i in range(int(24/int(config['split_day'])))]

            elif config['split_day'] == 'peak':
                print('Splitting data into peak hours')
                peaks = [[6, 7, 8, 9], [10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], [22, 23, 0, 1, 2, 3, 4, 5]]
                hour_idx = df.index.hour.astype(int)
                dfs = [df[hour_idx.isin(peak)] for peak in peaks]

            else: 
                print('Splitting data into one group', config['split_day'])
                dfs = [df]

            # print('Unique hours in each group', df.index.hour.value_counts())
            # for i, df in enumerate(dfs): print(f'DF {i} shape : {df.shape}')
        else:
            dfs = [df]
            
        return dfs

    def time_series_cv_splits(cv=5, valid_days=7):
        test_samples = valid_days * 24
        tscv = TimeSeriesSplit(n_splits=cv, test_size=test_samples)
        return tscv

    def add_lag(X, y, n):

        # Make a copy of the datasets to avoid modifying the original ones
        X_lag = X.copy()
        y = y.copy()
        # Add col for publication date
        # Find last 2 pm
        # print(X.head())

        indices_at_2pm = X_lag.between_time('14:00', '14:00').index

        # Iterate through each 2 PM index and add the labels from the previous day as new features
        for i in range(len(indices_at_2pm)):
            idx = indices_at_2pm[i]
            # Define the start and end of the previous day
            start_prev_day = (idx - pd.Timedelta(days=1)).replace(hour=0, minute=0, second=0)
            end_prev_day = (idx - pd.Timedelta(days=1)).replace(hour=23, minute=59, second=59)

            if i == len(indices_at_2pm)-1:
                next_idx = X_lag.index[-1]
            else:
                next_idx = indices_at_2pm[i+1]

            # Extract labels from the previous day
            prev_day_labels = y.loc[start_prev_day:end_prev_day]
            # for i in range(24):
            # Ensure there are 24 labels (one for each hour)
            if len(prev_day_labels) == 24:
                # Add each label as a new feature column for the row at the current 2 PM index
                for hour, label in enumerate(prev_day_labels.values.flatten(), 1):
                    X_lag.loc[idx:next_idx, f'prev_day_label_{hour}'] = label
                # print(X_lag.dropna().head())
            else:
                print(f"Missing data for the full day before {indices_at_2pm[i]}")


        # Consider last day
        idx = indices_at_2pm[-1]
        # Define the start and end of the previous day
        start_prev_day = (idx - pd.Timedelta(days=1)).replace(hour=0, minute=0, second=0)
        

        # print( X_lag.dropna().shape)
        # print(y.loc[X_lag.dropna().index].shape)
        return X_lag.dropna(), y.loc[X_lag.dropna().index]