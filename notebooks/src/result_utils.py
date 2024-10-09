import pandas as pd
import os

def get_nb_splits(folder_name):
    last = folder_name.split('_')[-1]
    if last == 'peak':
        return 4
    try: 
        last = int(last)
    except ValueError as e:
        prev = last.split('\\')[0]
        try:
            if prev == 'peak':
                return 4
            last = int(prev)
        except ValueError as e:
            return 1
    # print('Last:', last)
    if last <= 0: return 1
    if last == 24: return 1
    return 24 // last

def read_predictions_diff_folders(folder_names, RES_DIR):
    # Load all results in Folder 
    print('Folder names:', folder_names)
    print('RES_DIR:', RES_DIR)

    results_combined = {}
    for folder_idx in range(len(folder_names)):
        results={}

        folder_path = os.path.join(RES_DIR, folder_names[folder_idx])
        folder_path = os.path.join(folder_path, 'results')
        if not os.path.exists(folder_path):
            print('Folder does not exist', folder_path)
            continue
        nb_splits = get_nb_splits(folder_path)
        print('-' * 50)
        print('Obtaining results from', folder_path, 'with nb of hours in a split:', nb_splits)
        results[folder_names[folder_idx]] = {}
        nb_preds = {}
        for n in range(nb_splits): 
            results[folder_names[folder_idx]][n] = []
            nb_preds[n] = 0

        base_beg, base_end = None, None
        base_times = None
        base_model = None
        print('nb preds', nb_preds)
        
        for fn in os.listdir(folder_path):
            if not fn.endswith('.csv'):
                continue
            fn_split = fn.split('.')[0].split('_')
            key = int(fn_split[0])
            model_name = '_'.join   (fn_split[1:])
            print('-'*25, 'Model name:', model_name, '-'*25)
            print('Key:', key)
            try:
                df = pd.read_csv(os.path.join(folder_path,fn))
            except FileNotFoundError as e:
                print('File not found', fn)
                continue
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
            
            if nb_preds[key] == 0:
                nb_preds[key] = df.shape[0]
                base_times = df.index
                base_beg = df.index[0]
                base_end = df.index[-1]
                base_model = df
            else:
                if nb_preds[key]>df.shape[0]:
                    # continue
                    print('Number of predictions not consistent', nb_preds[key], df.shape[0])
                    day_fst = df.index[0]
                    day_lst = df.index[-1]

                    missing_beg = base_model[:day_fst].shape[0]-1
                    missing_end = base_model[day_lst:].shape[0]-1
                    print('Missing beg:', missing_beg)
                    print(base_times[missing_end:].shape)
                    beg_df = pd.DataFrame({model_name: [None]*missing_beg,'date': base_times[:missing_beg]}).set_index('date')
                    end_df = pd.DataFrame({model_name: [None]*missing_end,'date': base_times[-missing_end:]}).set_index('date')

                    df = pd.concat([beg_df, df, end_df], axis=0)

                elif nb_preds[key]<df.shape[0]:
                    print('Number of predictions not consistent', nb_preds[key], df.shape[0])
                    continue
            
            print(df.head())
            print(folder_names[folder_idx])
            print(key)
            results[folder_names[folder_idx]][key].append(df)
        # print('qr vs simple avg', results_combined['qlearning'].index == results_combined['simple_avg'].index)
        results_combined[folder_names[folder_idx]] = []
        for k, v in results[folder_names[folder_idx]].items():
            print('Key:', k)
            print('v', v)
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

