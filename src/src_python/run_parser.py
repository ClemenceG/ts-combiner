import pandas as pd
import os
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
import sys
import yaml
from .prediction_parsing import for_input

# from .prediction_parsing import PredictionParser


def read_config(config_file:str) -> dict:
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    return config

def load_and_update_config_data(config_file, train_file='', output_path='', name='', 
                                train_ratio='', train_window='', adap_update='', split_day='', step=''):
    
    if not(train_file == None or train_file == ''):
        print(f'Data file provided: {train_file}')   
        print(f'Config file provided: {config_file}')    
        config = read_config(config_file)
        config['data']['train_file'] = train_file
        
    elif (config_file == None or config_file == ''):
        print("Specify accessible data file")
        print(f'{sys.argv[1]} not found')
        sys.exit(1)
    else:
        print(f'Config file provided: {config_file}')    
        config = read_config(config_file)
    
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
    df = for_input(config, train_file)  # Load data and update config file

    config['split_str'] = str(config['train_ratio']) if config['train_ratio'] < 1 and config['train_ratio'] > 0 else str(int(config['train_ratio']))
    new_folder = config['name']+"_"+config['split_str']+"_"+str(config['train_window'])+"_"+str(config['step'])+"_"+str(config['split_day'])+"/"
    config['final_output'] = os.path.join(config['output_path'], new_folder)
    if config['python_models'] == None or len(config['python_models']) == 0:
        raise Exception('No model specified in config file')

    return df, config
