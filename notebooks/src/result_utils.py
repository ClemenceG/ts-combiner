import pandas as pd
import os

def load_results(folder_path, folder_names, RES_DIR, nb_splits):
    # Load all results in Folder 
    results_combined = {}
    for folder_idx in range(len(folder_names) - 1):
        results=[]
        folder_path = os.path.join(RES_DIR, folder_names[folder_idx])
        res_files =  ['python_results.csv', 'julia_results.csv'] #
        try:
            if int(folder_path.split('_')[-1]) == 0:
                nb_splits = 0
            else: nb_splits = 24 // int(folder_path.split('_')[-1])
        except ValueError as e:
            if int(folder_path.split('_')[-2]) == 0:
                nb_splits = 0
            else: nb_splits = 24 // int(folder_path.split('_')[-2])

        print('Folder path, nb of hours in a split:', folder_path, nb_splits)
        if nb_splits == 0: range_idx = 1
        else: range_idx = nb_splits
        for n in range(range_idx):
            print('Split', n)
            curr_res = []
            col_names = set()
            
            for fn in res_files:
                fn = f'{n}_'+fn
                try:
                    df = pd.read_csv(os.path.join(folder_path,fn))
                except FileNotFoundError as e:
                    print('File not found', fn)
                    continue
                df.date = pd.to_datetime(df.date)
                df.set_index('date', inplace=True)
                print("OPENING ", fn)
                try:
                    df.drop(labels="Unnamed: 0", axis=1, inplace=True)
                    print('Dropped Unnamed')
                except KeyError as e:
                    print("No Unnamed: 0 col")
                if len(col_names)==0:
                    col_names = set(df.columns)
                else:
                    col_conserved = set(df.columns) - col_names
                    df = df.loc[:, list(col_conserved)]
                    col_names.update(col_conserved)        
                curr_res.append(df)
            curr_res = pd.concat(curr_res, axis=1)

            results.append(curr_res)
        print(results)
        for r in results:
            print(r.shape)
        # if len(results)>1:
        results = pd.concat(results, axis=0)
        # else:
        #     results = ru[0]

        N = results.shape[0]
        print('Final shape', results.shape)
        # print(results.head())
        # print('All models',col_names)
        # pd.isna(results.sort_index()).sum(axis=0)
        results_combined[folder_names[folder_idx]] = results
    # results_combined = pd.concat(results_combined, axis=0)
    print('Results combined', results_combined.keys())
    return results_combined


def read_coefs(folder_path, models):
    coef_dict = {}
    col_names = []

    for coef_file in os.listdir(folder_path):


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