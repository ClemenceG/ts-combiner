import pandas as pd
import os

def get_nb_splits(folder_name):
    try:
        if type(folder_name.split('_')[-1]) != int:
            nb_splits = 1
        elif int(folder_name.split('_')[-1]) <= 0:
            nb_splits = 1
            
        elif  int(folder_name.split('_')[-1]) == 24: nb_splits = 1
        else: nb_splits = 24 // int(folder_name.split('_')[-1])
    except ValueError as e:
        if int(folder_name.split('_')[-2]) == 0:
            nb_splits = 1
        elif  int(folder_name.split('_')[-2]) == 24: nb_splits = 1
        else: nb_splits = 24 // int(folder_name.split('_')[-2])
    return nb_splits

def read_results(folder_names, RES_DIR):
    # Load all results in Folder 
    print('Folder names:', folder_names)
    print('RES_DIR:', RES_DIR)

    results_combined = {}
    for folder_idx in range(len(folder_names)):
        results={}

        folder_path = os.path.join(RES_DIR, folder_names[folder_idx])
        folder_path = os.path.join(folder_path, 'results')
        try:
            files = os.listdir(folder_path)
        except FileNotFoundError as e:
            print('Folder not found:', folder_path)
            continue
        # res_files =  ['python_results.csv', 'julia_results.csv']

        nb_splits = get_nb_splits(folder_path)
        
        print('-' * 50)
        print('Obtaining results from', folder_path, 'with nb of hours in a split:', nb_splits)
        results[folder_names[folder_idx]] = {}
        for n in range(nb_splits): results[folder_names[folder_idx]][n] = []
        nb_preds = 0
        
        for fn in files:
            if not fn.endswith('.csv'):
                continue
            fn_split = fn.split('.')[0].split('_')
            key = int(fn_split[0])
            model_name = '_'.join(fn_split[1:])
            print('-'*25, 'Model name:', model_name, '-'*25)

            try:
                df = pd.read_csv(os.path.join(folder_path,fn))
            except FileNotFoundError as e:
                print('File not found', fn)
                continue
            print(df.head())
            print('Shape:', df.shape)
            
            print("Opening ", fn)
            # curr_res = process_results(df, model_name)
            df.date = pd.to_datetime(df.date)
            print('Shape:', df.shape)
            df.set_index('date', inplace=True)
            df.rename(columns={'prediction': model_name}, inplace=True)

            try:
                df.drop(labels="Unnamed: 0", axis=1, inplace=True)
                print('Dropped Unnamed')
            except KeyError as e:
                print("No Unnamed: 0 col")
            if nb_preds==0:
                nb_preds = df.shape[0]
            else:
                if nb_preds!=df.shape[0]:
                    print('Number of predictions not consistent', nb_preds, df.shape[0])
                    continue
            results[folder_names[folder_idx]][key].append(df)
        results_combined[folder_names[folder_idx]] = []
        for k, v in results[folder_names[folder_idx]].items():
            results[k] = pd.concat(v, axis=1)
            results_combined[folder_names[folder_idx]].append(results[k])


        results_combined[folder_names[folder_idx]] = pd.concat(results_combined[folder_names[folder_idx]], axis=0)
    print('Results combined', results_combined.keys())
    return results_combined


def read_coefs(folder_path, models):
    coef_dict = {}
    col_names = []
    try:
        files = os.listdir(folder_path)
    except FileNotFoundError as e:
        print('Folder not found:', folder_path)
        return coef_dict, col_names

    for coef_file in files:
        if not coef_file.endswith('.csv'): continue

        # folder_path = os.path.join(folder_path, coef_file)

        model = coef_file.split('_')[1:-1]
        if len(model)==1:
            model = model[0]
        else:
            model = '_'.join(model)
        if model in ['python', 'julia']:
            continue

        if model not in coef_dict.keys():
            coef_dict[model] = []
            print('Model:', model)  
        
        df = pd.read_csv(os.path.join(folder_path,coef_file))

        df.date = pd.to_datetime(df.date)

        df.set_index('date', inplace=True)
        if "Unnamed: 0" in df.columns:
            df.rename({"Unnamed: 0": "bias"}, axis=1, inplace=True)
            print('Renamed Bias')
        else:
            try:
                df.columns = models    
            except:
                print('df.columns:', df.columns)

        coef_dict[model].append(df)
    coef_dict = {k: pd.concat(v, axis=0) for k,v in coef_dict.items()}

    # for i in coef_dict.values(): assert len(i) == nb_splits
    
        
    return coef_dict, col_names

