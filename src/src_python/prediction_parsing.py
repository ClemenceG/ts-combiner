import pandas as pd
import os
from datetime import datetime

def get_nb_splits(folder_name):
    for el in ['/', '\\']:
        #### Ugly FIXES
        if len(folder_name.split('_')[-1].split(el)) >1:
            # print('Removing ', el, 'from ', folder_name)
            folder_name = folder_name.split(el)[-2]
        
        if len(folder_name.split('_')[-1].split(el)) > 1:
            # print('Removing ', el, 'from ', folder_name)
            folder_name = folder_name.split(el)[-2]
    try:
        if folder_name.split('_')[-1] == "peak":
            return 4
        elif int(folder_name.split('_')[-1]) <= 0:
            nb_splits = 1
            
        elif  int(folder_name.split('_')[-1]) == 24: nb_splits = 1
        else:
            nb_splits = 24 // int(folder_name.split('_')[-1])
    except ValueError as e:
        if int(folder_name.split('_')[-2]) == 0:
            nb_splits = 1
        elif  int(folder_name.split('_')[-2]) == 24: nb_splits = 1
        else: nb_splits = 24 // int(folder_name.split('_')[-2])
        
    return nb_splits


def get_BQ_attributes(input_dir:str, testing=None, store=False, target='BQ', out_dir='analysis', test_file_idx=0):
    target = 'BQ'
    folder_names = os.listdir(input_dir)

    base_models = {
        '20m': ([f'M{i}' for i in range(1, 21)], ['M1','M4']),
        '3m': (['p', 'ch', 'y'],['p', 'ch', 'y'])
    }

    print(folder_names)

    if testing == 'adap':
        if 'analysis' in folder_names:
            folder_names.remove('analysis')

        folder_names = [folder_name + '/' + os.listdir(input_dir + folder_name + '/')[0] for folder_name in folder_names if len(folder_name.split('_')) == 5]
    else:
        folder_names = [folder_name for folder_name in folder_names if len(folder_name.split('_')) == 5]
    outpath = os.path.join(input_dir, out_dir) if out_dir and store else None

    test_file = folder_names[test_file_idx]
    if testing == 'adap' and out_dir:
        out_dir += test_file.split('/')[0] + '_' + test_file.split('/')[1]
    # test_file = folder_names[10]

    step = int(test_file.split('_')[-2])

    print(test_file, '\nstep :', step)
    base = test_file.split('_')[0].split('/')[1] if testing == 'adap' else test_file.split('_')[0]
    OG_MODELS = base_models[base][0]
    best_base = base_models[base][1]
    return target, folder_names, base, outpath, OG_MODELS, best_base, test_file


def for_multiple_experiments(folder_names: list, dir:str, prediction_type='in-sample predictions')-> dict:
    """
        Extract predictions for multiple experiments (different folder for each exp)

        - prediction_type={'in-sample predictions', 'out-of-sample predictions', 'last in-sample', 'last predictions'}
        Output: Dict(key = Experiment Name, Value= Dataframe with predictions from read_experiment_predictions)
    """
    print('Reading predictions from', folder_names)
    results={}
    
    for folder in folder_names:

        print('Reading predictions from experiment', folder)


        folder_path = os.path.join(os.path.join(dir, folder), prediction_type)
        if not os.path.exists(folder_path):
            print('Folder does not exist', folder_path)
            continue
        results[folder] = for_one_experiment(folder_path)
    return results

def get_one_folder_BQ_attributes(input_dir:str, store=False, target='BQ', out_dir='analysis'):
    target = 'BQ'

    base_models = {
        '20m': ([f'M{i}' for i in range(1, 21)], ['M1','M4']),
        '3m': (['p', 'ch', 'y'],['p', 'ch', 'y'])
    }

    outpath = os.path.join(input_dir, out_dir) if out_dir and store else None

    step = int(input_dir.split('_')[-2])

    print(input_dir, '\nstep :', step)
    base = input_dir.split('/')[-1].split('_')[0]
    OG_MODELS = base_models[base][0]
    best_base = base_models[base][1]
    return target, base, outpath, OG_MODELS, best_base, input_dir, step

def for_one_experiment(folder_path, verbose=False) -> pd.DataFrame:
    """
        Extract predictions for One Experiment 
        - Combining different day splits
        Output:
        - Dataframe: Column models
    """

    nb_splits = get_nb_splits(folder_path)
    if verbose:
        print('-' * 50)
        print('Obtaining results from', folder_path, 'with nb of hours in a split:', nb_splits)
    results = {}
    
    nb_preds = {}
    for n in range(nb_splits):
        results[n] = []            
        nb_preds[n] = 0

        base_beg, base_end = None, None
        base_times = None
        base_model = None
    
    for fn in os.listdir(folder_path):
        if not(fn.endswith('.csv')) or fn[:5] == "error":
            continue

        fn_split = fn.split('.')[0].split('_')
        split_idx = int(fn_split[0])
        model_name = '_'.join(fn_split[1:])
        if verbose: 
            print('-'*25, 'Model name:', model_name, '-'*25)
        
            print("Opening ", fn)
        try:
            df = pd.read_csv(os.path.join(folder_path,fn))
            
        except FileNotFoundError as e:
            print('File not found', fn)
            continue
        # print(df.head())

        # curr_res = process_results(df, model_name)
        if 'date' not in df.columns: 
            if verbose: print('No date column', fn)
            continue
        # print(df.date)
        # try:
        df.date = pd.to_datetime(df.date, format='mixed')
            # Process Julia Dates
            # df.date = pd.to_datetime(df.date, format="%Y-%m-%dT00:%H:%M.0")
        # except ValueError as e:
        #     df.date = pd.to_datetime(df.date, format='%Y-%m-%d %H:%M:%S')
        # print('Shape:', df.shape)
        df.set_index('date', inplace=True)
        df.rename(columns={'prediction': model_name}, inplace=True)
        if verbose: 
            print('Shape:', df.shape)
            print('First date:', df.index[0])
            print('Last date:', df.index[-1])

        try:
            df.drop(labels="Unnamed: 0", axis=1, inplace=True)
            print('Dropped Unnamed')
        except KeyError as e:
            pass
            # print("No Unnamed: 0 col")

        if nb_preds[split_idx]==0:
            nb_preds[split_idx] = df.shape[0]
            base_times = df.index
            base_beg = df.index[0]
            base_end = df.index[-1]
            base_model = df
        else:
            if nb_preds[split_idx]>df.shape[0]:
                # continue
                print('Number of predictions not consistent', nb_preds[split_idx], df.shape[0])
                day_fst = df.index[0]
                day_lst = df.index[-1]

                missing_beg = base_model[:day_fst].shape[0]-1
                missing_end = base_model[day_lst:].shape[0]-1
                print('Missing beginning:', missing_beg)
                print(base_times[missing_end:].shape)
                beg_df = pd.DataFrame({model_name: [None]*missing_beg,'date': base_times[:missing_beg]}).set_index('date')
                end_df = pd.DataFrame({model_name: [None]*missing_end,'date': base_times[-missing_end:]}).set_index('date')

                df = pd.concat([beg_df, df, end_df], axis=0)
            elif nb_preds[split_idx]<df.shape[0]:
                print('Number of predictions not consistent', nb_preds[split_idx], df.shape[0])
                continue

        results[split_idx].append(df)
    results_combined = []
    for k, v in results.items():
        # print('Key:', k)
        results[k] = pd.concat(v, axis=1)

        results_combined.append(results[k])
    # for i in range(len(results_combined)):
    #     print('Results:', results_combined[i].head())

    results_combined = pd.concat(results_combined, axis=0)
    # print('Results:', results_combined)
    # print('Results combined', results_combined.keys())
    return results_combined

def for_input(config, data_file=''):

    drop_cols = config['drop_columns'].append('Unnamed: 6') if 'drop_columns' in config.keys() else ['Unnamed: 6']
    train_file = config.get('data', None).get('train_file', None) if data_file == '' else data_file


    if (data_file == '' or data_file == None) and 'test_file' in config.get('data', None).keys():
        train_df = _from_raw_csv(train_file, drop_cols=drop_cols, target=config['target']) 
        test_df = _from_raw_csv(config['data']['test_file'], drop_cols=drop_cols, target=config['target'])
        # print(f'Concatenating {train_df.head()} and {test_df.head()}')
        df = pd.concat([train_df, test_df], axis=0)
        config['end_train_date'] = train_df.index[-1]
        config['train_ratio'] = train_df.shape[0]
        config['end_train_idx'] = train_df.shape[0]
        # config['start_valid'] = test_df.index[0]
        # train_ratio = train_df.shape[0] / df.shape[0]
        # config['train_ratio'] = math.floor(train_ratio *10000)/10000
        print(f'Using test file', config['data']['test_file'])
    elif 'train_ratio' in config.keys():
        df = _from_raw_csv(train_file, drop_cols=drop_cols, target=config['target'])

        train_ratio =  float(config['train_ratio']) if 'train_ratio' in config.keys() else 0.8
        assert train_ratio <= 1 and train_ratio >= 0, "Train Ratio must be between 0,1"
        print(f'Splitting {data_file} into train/test data with train ratio {train_ratio}') 
        # train_ratio = float(config['train_ratio'])
        config['train_ratio'] = train_ratio
    else:
        print('No train_ratio specified in config file. Defaulting to 0.8')
        df = _from_raw_csv(train_file, drop_cols=drop_cols, target=config['target'])
        config['train_ratio'] = 0.8

    config['split_str'] = str(round(config['train_ratio']))

    print(df.head())
    print(f'Train Ratio:', config['train_ratio'])
    # print(f'Last train date:', df.index[int(train_ratio * df.shape[0])])

    return df

def _from_raw_csv(fn, drop_cols:list, target = 'BQ', verbose=True) -> pd.DataFrame:
    """
    Returns: one dataframe target and input columns
    """
    log_messages = f'Loading file: {fn}\n'
    df = pd.read_csv(fn)
    
    temp_date = df.iloc[0]['date']


    try:
        datetime.strptime(str(int(temp_date)), "%Y%m%d%H%M")
        df['date'] = pd.to_datetime(df['date'], format='%Y%m%d%H%M')
    except ValueError as e:
        try:
            df['date'] = df['date'].str.split('.', expand=True)[0]
            df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%dT%H:%M:%S')    
        except ValueError as e:
            try:
                datetime.strptime(str(temp_date), "%Y-%m-%d %H:%M:%S")
                df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d %H:%M:%S')
            except ValueError as e:
                print('Invalid datetime format: must be %Y%m%d%H%M, %Y-%m-%d %H:%M or %Y-%m-%d %H:%M:%S')
                exit()

    df = _drop_cols(df, drop_cols)

    log_messages += '------------------------\n'
    log_messages += f'Initial Count: {df.shape[0]}\n'
    print(df.head())
    start = df.iloc[0]['date']
    end = df['date'].iloc[-1]

    log_messages += f'Start date: \t{start}\n'
    log_messages += f'End date: \t{end}\n'
    log_messages += f'Day Count: \t{end - start}\n'
    # Drop NA not in target
    models = [col for col in df.columns if target != col]
    df.dropna(subset=models, inplace=True)
    # df.dropna(subset=[], inplace=True)
    log_messages += '-------------------------\n'
    start = df['date'].iloc[0]
    end = df['date'].iloc[-1]
    log_messages += f'Final start date: \t{start}\n'
    log_messages += f'Final end date: \t{end}\n'
    log_messages += f'Final day Count: \t{end - start}\n'
    df.set_index('date', inplace=True)
    log_messages += 'Final Header:\n'
    log_messages += f'{df.head()}\n'
    

    

    # log_messages += 'DataTypes: \n'
    # log_messages += f'{df.dtypes}\n'

    # self.df = df

    if verbose:
        print(log_messages)
    return df

def _drop_cols(df, drop_cols):
    drop_cols.append('timestamp')
    drop_cols.append('Unnamed: 0')
    drop_cols.append('Unnamed: 6')
    for col in drop_cols:
        if col in df.columns:
            print(f'Dropping {col}')
            df.drop(col, axis=1, inplace=True) 
        # else:
            # print(f'{col} not found in column names')
    print(f'Columns: {df.columns}')
    return df