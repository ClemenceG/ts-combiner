import pandas as pd
import os
# Durbins Watson Test from Statsmodels
from statsmodels.stats.stattools import durbin_watson
import matplotlib.pyplot as plt

names_meta = {
    'invmse': 'Inverse MSE',
    'lasso': 'Lasso',
    'ridge': 'Ridge',
    'backslash': 'OLS (Backslash)',
    'coorddescent': 'OLS',
    'simple_avg': 'Simple Average',
    'cholesky': 'OLS',
    'qr_decomposition': 'OLS (QR Decomp.)', # QR Decomposition
    'linear_constrained': 'Constrained Model',
    'ch': 'CM1 - Canonical Model',
    'p': 'PUISCLIM - Canonical Model',
    'y': 'Y - AI Canonical Model',
    'pcr': 'PCA + OLS',
    'lasso_sklearn': 'Lasso Sklearn',
    'ridge_sklearn': 'Ridge Sklearn',
    'linear_constrained_highs': 'Constrained Model (Sum=1, Positive)',
    'linear_constrained': 'Constrained Model (Sum=1, Positive)',
    'lin_constrained_highs': 'Constrained Model (Sum=1, Positive)',
    'mse_sum_positive': 'Linear Constrained (Sum=1, Positive)',
    'mse_positive': 'Linear Constrained (Positive)',
    'glm': 'OLS (lm)'
}

def convert_model_name(name):
    if name in names_meta:
        return names_meta[name]
    return name

def convert_model_names(name):
    if 'error' in name:
        name_split = name.split('_')
        

        for i in range(len(name_split)-1, 0, -1):
            joined_name = '_'.join(name_split[:i])
            if joined_name[0] == 'm' and name[1:].isdigit():
                return f'AI Model {name[1:]}'
            if joined_name[-9:] == 'intercept':
                return f'{convert_model_name(name[:-9])} + Intercept'
            if joined_name in names_meta:
                return convert_model_name(joined_name)
    if len(name.split('_')) > 4:
        name_split = name.split('_')
        for i in range(1, len(name_split)):
            joined_name = '_'.join(name_split[-i:])
            run_name = '_'.join(name_split[:-i])
            if joined_name[0] == 'm' and joined_name[1:].isdigit():
                return f'Run: {run_name}; AI Model {joined_name[1:]}'
            if joined_name[-9:] == 'intercept':
                return f'Run: {run_name}; {convert_model_name(joined_name[:-9])} + Intercept'
            if joined_name in names_meta:
                return f'Run: {run_name}; {convert_model_name(joined_name)}'
    
    if name[0] == 'm' and name[1:].isdigit():
        return f'AI Model {name[1:]}'
    if name[-9:] == 'intercept':
        return f'{convert_model_name(name[:-9])} + Intercept'
    if name in names_meta:
        return names_meta[name]
    return name


metric_names = {
    'error_mean': 'Mean Error',
    'abs_error_mean': 'Mean Absolute Error',
    'sqr_error_mean': 'Mean Squared Error',
    'ap_error_mean': 'Mean Absolute Percentage Error',
    'above_700_frequency': 'Frequency of Abs. Errors >700',
    'above_900_frequency': 'Frequency of Abs. Errors >900',
    'error_median': 'Median Error',
    'abs_error_median': 'Median Absolute Error',
    'sqr_error_median': 'Median Squared Error',
    'ap_error_median': 'Median Absolute Percentage Error',
    'error_skewness': 'Error Skewness',
    'error_durbin_watson': 'Error Durbin-Watson',
    'error_std': 'Error Std. Dev.',
    'abs_error_std': 'Abs. Error Std. Dev.',
    'sqr_error_std': 'Sqr. Error Std. Dev.',
    'ap_error_std': 'Abs. Perc. Error Std. Dev.',
    'abs_error': 'Abs. Error',
    'sqr_error': 'Square Error',
    'ap_error': 'Abs. Percentage Error',
    'abs_error_max': 'Max Abs. Error',
    'sqr_error_max': 'Max Square Error',
    'ap_error_max': 'Max Abs. Percentage Error',
}


def convert_metric_names(name):
    if name in metric_names:
        return metric_names[name]
    else:
        # print('Not found:', name)
        return name
    




color_list = [
    "aliceblue", "antiquewhite", "aqua", "aquamarine", "azure",
    "beige", "bisque", "black", "blanchedalmond", "blue",
    "blueviolet", "brown", "burlywood", "cadetblue",
    "chartreuse", "chocolate", "coral", "cornflowerblue",
    "cornsilk", "crimson", "cyan", "darkblue", "darkcyan",
    "darkgoldenrod", "darkgray", "darkgrey", "darkgreen",
    "darkkhaki", "darkmagenta", "darkolivegreen", "darkorange",
    "darkorchid", "darkred", "darksalmon", "darkseagreen",
    "darkslateblue", "darkslategray", "darkslategrey",
    "darkturquoise", "darkviolet", "deeppink", "deepskyblue",
    "dimgray", "dimgrey", "dodgerblue", "firebrick",
    "floralwhite", "forestgreen", "fuchsia", "gainsboro",
    "ghostwhite", "gold", "goldenrod", "gray", "grey", "green",
    "greenyellow", "honeydew", "hotpink", "indianred", "indigo",
    "ivory", "khaki", "lavender", "lavenderblush", "lawngreen",
    "lemonchiffon", "lightblue", "lightcoral", "lightcyan",
    "lightgoldenrodyellow", "lightgray", "lightgrey",
    "lightgreen", "lightpink", "lightsalmon", "lightseagreen",
    "lightskyblue", "lightslategray", "lightslategrey",
    "lightsteelblue", "lightyellow", "lime", "limegreen",
    "linen", "magenta", "maroon", "mediumaquamarine",
    "mediumblue", "mediumorchid", "mediumpurple",
    "mediumseagreen", "mediumslateblue", "mediumspringgreen",
    "mediumturquoise", "mediumvioletred", "midnightblue",
    "mintcream", "mistyrose", "moccasin", "navajowhite", "navy",
    "oldlace", "olive", "olivedrab", "orange", "orangered",
    "orchid", "palegoldenrod", "palegreen", "paleturquoise",
    "palevioletred", "papayawhip", "peachpuff", "peru", "pink",
    "plum", "powderblue", "purple", "red", "rosybrown",
    "royalblue", "rebeccapurple", "saddlebrown", "salmon",
    "sandybrown", "seagreen", "seashell", "sienna", "silver",
    "skyblue", "slateblue", "slategray", "slategrey", "snow",
    "springgreen", "steelblue", "tan", "teal", "thistle", "tomato",
    "turquoise", "violet", "wheat", "white", "whitesmoke",
    "yellow", "yellowgreen"
]

import numpy as np

def calculate_error(actual, predicted):
    return predicted - actual

def calculate_abs_error(actual, predicted):
    return np.abs(calculate_error(actual, predicted))

def calculate_sqr_error(actual, predicted):
    return np.square(calculate_abs_error(actual, predicted))

def calculate_above_threshold(actual, predicted, threshold):
    return calculate_abs_error(actual, predicted) > threshold

def calculate_abs_percent_error(actual, predicted):
    return calculate_abs_error(actual, predicted)/actual*100  

     
    
metrics = {
    'error': calculate_error,
    'abs_error': calculate_abs_error,
    'sqr_error': calculate_sqr_error,
    'ap_error': calculate_abs_percent_error,
    'above_700': [700, calculate_above_threshold],
    'above_900': [900, calculate_above_threshold],
    'Max Prediction': max,
    'Min Prediction': min,
    # 'median_absolute_error': median_absolute_error,
}

def apply_and_summarize_metrics(results_combined, target, models, step, metrics=metrics):
    errors = apply_metrics_to_df(results_combined, target, models, metrics)
    errors_summary = summarize_metrics(errors, models, step, metrics)

    return metrics, errors, errors_summary

def apply_metrics_to_df(df, target:pd.DataFrame, model_columns:list, metrics=metrics):

    results = df.copy()
    curr = {}
    for col in model_columns:
        try:

            for metric_name, metric_func in metrics.items():
                if isinstance(metric_func, list):  # For threshold-based metrics
                    threshold, func = metric_func
                    curr[f'{col}_{metric_name}'] = func(target, results[col], threshold)
                else:
                    curr[f'{col}_{metric_name}'] = metric_func(target, results[col])
        except:
            # print(f'Error calculating metrics for {col}')
            continue
    curr = pd.DataFrame(curr)
    results = pd.concat([results, curr], axis=1)
    return results


def summarize_df(df):
    summary = pd.DataFrame(df.describe()).drop("count", axis=0).T
    pres_summary = (
        summary.style.background_gradient()
        .set_table_attributes("style = 'display: inline'")
        .set_caption("Statistics of the Dataset")
        .set_table_styles([{"selector": "caption", "props": [("font-size", "16px")]}])
    )
    display(pres_summary)
    return summary

def summarize_metrics(df, model_columns, step=0, metrics = ['error', 'abs_error', 'sqr_error','ap_error','above_700', 'above_900', 'Max Prediction', 'Min Prediction'], 
                      threshold_suffixes=['above_'], error_suffix='error'):
    N = df.shape[0]
    if step <= 0: step = N
    idx = 0
    combined_summary = []
    while idx < N:
        summary = {}
        curr_df= df.iloc[idx:idx+step]
        idx += step
        
        for col in model_columns:
            summary[col] = {}

            summary[col]['Max Prediction'] = max(curr_df[col])
            summary[col]['Min Prediction'] = min(curr_df[col])
            
            for metric_col in df.columns:
                if metric_col == col or 'date' in metric_col:
                    continue
                    
                if metric_col.startswith(col):
                    if metric_col[len(col) + 1:] in metrics:
                        metric_name = metric_col[len(col) + 1:]
                    elif metric_col.split('_')[-1] in metrics:
                        metric_name = metric_col.split('_')[-1]
                    elif len(metric_col.split('_')) > 2 and (metric_col.split('_')[-2]+'_'+metric_col.split('_')[-1]) in metrics:
                        metric_name = metric_col.split('_')[-2]+'_'+metric_col.split('_')[-1]
                    else:
                        # print(f'Pass {metric_col}')
                        continue
                    # print(f'Processing {metric_col}')
                    
                    # Threshold Metrics
                    if any(metric_name.startswith(suffix) for suffix in threshold_suffixes):
                        frequency = curr_df[metric_col].sum()
                        summary[col][metric_name + '_frequency'] = round(frequency/N * 100, 2)

                    # Error Metrics
                    elif metric_name.endswith(error_suffix):
                        # quantiles = curr_df[metric_col].quantile([0.25, 0.5, 0.75]).to_dict()
                        # summary[col].update({f'{metric_name}_quantile_{k}': v for k, v in quantiles.items()})
                        
                        mean = curr_df[metric_col].mean()
                        std = curr_df[metric_col].std()


                        summary[col][metric_name + '_mean'] = round(mean, 2)
                        summary[col][metric_name + '_std'] = round(std, 2)
                        

                        if metric_name == 'error':
                            # Calculate Skewness
                            skewness = curr_df[metric_col].skew()
                            summary[col][metric_name + '_skewness'] = round(skewness, 3)                  
                            # Durbin-Watson Test
                            durbin_watson_metric = durbin_watson(curr_df[metric_col])
                            summary[col][metric_name + '_durbin_watson'] = round(durbin_watson_metric, 3)

                            # Calculate Median
                            median = curr_df[metric_col].median()
                            summary[col][metric_name + '_median'] = round(median, 2)
                        if metric_name == 'abs_error':
                            summary[col][metric_name + '_max'] = curr_df[metric_col].max()




                    # Non-Threshold Non-Error Metrics
                    else:
                        mean = curr_df[metric_col].mean()
                        std = curr_df[metric_col].std()
                        summary[col][metric_name + '_mean'] = mean
                        summary[col][metric_name + '_std'] = std

        # Convert summary dictionary to a DataFrame for better readability
        summary_df = pd.DataFrame.from_dict(summary, orient='index')
        # summary_df['Model'] = model_columns
        summary_df = summary_df.reset_index().rename(columns={'index': 'Model'})
        summary_df = summary_df.set_index('Model')
        combined_summary.append(summary_df)
        

    if len(combined_summary) == 1:
        return combined_summary[0]
    return combined_summary



def custom_coloring_func(series, col, min_val, max_val):    
    # Normalize the series
    denom = 1 if min_val == max_val else max_val-min_val
    if col == 'Error Durbin-Watson':
        normalized_vals = (np.abs(2 - series) - min_val) / denom
    else:
        normalized_vals = (np.abs(series) - min_val) / denom
    # Generate color for each value
    colors = [
        f'background-color: rgb({int(min((255 * (1-val)), 255) - 30)}, {int(min((255 * (1-val)), 255)) - 30}, 255)' 
        for val in normalized_vals
    ]
    return colors

def display_summary(summary_df, drop_columns=[], classifying='abs_error_mean', outpath=None) -> None:
    if 'Model' in summary_df.columns:
        summary_df = summary_df.set_index('Model')
    idx = summary_df.index
    summary_df = summary_df[~(idx.duplicated(keep='last'))]
    # print(summary_df)
    
    # print(summary_df.index)
    if len(drop_columns) != 0:
        for key_word in drop_columns:
            to_keep = summary_df.columns.drop(list(summary_df.filter(regex='.*'+key_word+'.*')))
            summary_df = summary_df[to_keep]
    
    if classifying != '' or classifying is not None:
        summary_df = summary_df.sort_values(by=[classifying], axis=0)

    summary_df.dropna(axis=1, how='any', inplace=True)
    summary_df.dropna(axis=0, how='any', inplace=True)
    
    summary_df.index = [convert_model_names(name) for name in summary_df.index]
    summary_df.columns = [convert_metric_names(name) for name in summary_df.columns]


    summary_df = summary_df[~(summary_df.index.duplicated(keep='last'))]
    styled_df = summary_df.style

    # print(summary_df.index)

    # Apply custom coloring if specified
    custom_coloring = ['Error Durbin-Watson', 'Error Skewness', 'Max Prediction', 'Min Prediction']
    for col in custom_coloring: 
        if col in summary_df.columns:
            if col in ['Max Prediction', 'Min Prediction']:
                styled_df.set_properties(**{'background-color': 'lightgray'}, subset=[col])
                continue
            if col == 'Error Durbin-Watson':
                sub_2 = np.abs(2-summary_df[col])
                
            if col == 'Error Skewness':
                sub_2 = np.abs(summary_df[col])
            min_val = sub_2.min()
            max_val = sub_2.max()
            styled_df.apply(custom_coloring_func, subset=[col], axis=1, col=col, min_val=min_val, max_val=max_val)



    # Apply gradient coloring for all other columns^
    for col in summary_df.columns:
        if col not in custom_coloring:
            col_min = np.abs(summary_df[col].min())
            col_max = np.abs(summary_df[col].max())
            styled_df.apply(custom_coloring_func, subset=[col], axis=1, min_val=col_min, max_val=col_max, col=col)

    styled_df = (
        styled_df.set_table_attributes("style = 'display: inline'")
        .set_caption("Statistics of the Dataset")
        .set_table_styles([{"selector": "caption", "props": [("font-size", "16px")]}])
        .format(precision=2)
        # .set_properties(**{'background-color': 'default'}, subset=['Max Prediction', 'Min Prediction'])
    )

    if outpath:
        f=open(os.path.join(outpath,'errors_summary.html'),"w") 
        f.write(styled_df.to_html())
        summary_df.to_csv(os.path.join(outpath, 'errors_summary.csv'))
        f.close()
    else:
        # f=open(os.join(outpath, 'summary.html'),"w")
        # f.write(styled_df.to_html())
        # f.close()
        return display(styled_df)
    
    return 


def get_nb_splits(folder_name):
    for el in ['/', '\\']:
        #### Ugly FIXES
        if len(folder_name.split('_')[-1].split(el)) >1:
            print('Removing last folder')
            folder_name = folder_name.split(el)[-2]
            print(folder_name)
        
        if len(folder_name.split('_')[-1].split(el)) > 1:
            print('Removing last folder')
            folder_name = folder_name.split(el)[-2]
            print(folder_name)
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


# Extract Predictions for Notebook Analysis
def load_multiple_experiment_predictions(folder_names: list, dir:str, prediction_type='in-sample predictions')-> dict:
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
        results[folder] = load_experiment_predictions(folder_path)
    return results
        

def load_experiment_predictions(folder_path) -> pd.DataFrame:
    """
        Extract predictions for One Experiment 
        - Combining different day splits
        Output:
        - Dataframe: Column models
    """

    nb_splits = get_nb_splits(folder_path)
    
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
        if not fn.endswith('.csv') or fn[:7] == "errors":
            continue
        fn_split = fn.split('.')[0].split('_')
        split_idx = int(fn_split[0])
        model_name = '_'.join(fn_split[1:])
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
            print('No date column', fn)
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
                print('Missing beg:', missing_beg)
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
        print('Key:', k)
        results[k] = pd.concat(v, axis=1)

        results_combined.append(results[k])
    # for i in range(len(results_combined)):
    #     print('Results:', results_combined[i].head())

    results_combined = pd.concat(results_combined, axis=0)
    # print('Results:', results_combined)
    # print('Results combined', results_combined.keys())
    return results_combined





#### Load Data For Notebooks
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
        folder_names = [folder_name + '/' + os.listdir(input_dir + folder_name + '/')[0] for folder_name in folder_names if folder_name not in ['4_best', '4_best.html', 'analysis', 'adap.png']]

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

def plot_last_day(predictions, target, base_models,out_dir=None):
    plt.figure(figsize=(20, 10))
    for model in predictions.columns:
        if model == target:
            plt.plot(predictions[target][-24:], label='True', color='black')
        elif model in base_models:
            plt.plot(predictions[model][-24:], label=model)
        else:
            plt.plot(predictions[model][-24:], label=model, linestyle='--')
    plt.legend()
    plt.title('Last day predictions')
    if out_dir:
        plt.savefig(f'{out_dir}/last_day_predictions.png')
    plt.show()

def vplot_metric(df, metric_name, model_list, path=None):
    col_names = [col+'_'+metric_name for col in model_list] 
    col_names = [col for col in col_names if col in df.columns]
    print(len(col_names))
    print(df[col_names].shape)
    ax = plt.subplot(1,1,1)
    # ax.yaxis.grid(color='gray', linestyle='dashed')
    ax.violinplot(df[col_names],
                      showmeans=False,
                      showmedians=True)

    ax.yaxis.grid(True)
    ax.set_xticks([y + 1 for y in range(len(col_names))])
    new_col = [convert_model_names(name) for name in col_names]
    print(new_col)
    ax.set_xticklabels(new_col, rotation='vertical')
    ax.set_xlabel('Models')
    ax.set_ylabel(convert_metric_names(metric_name))
    if path:
        plt.savefig(path + f'_{metric_name}.png')
    return ax

def plot_coefs_vs_time(coef_dict, exp_name, start_idx=0, end_idx=-1, figsize=(25, 30), outpath=None):

    # print(exp_name)

    subplot_labels = [k for k in coef_dict.keys()]
    rm = ['simple_avg', 'lin_constrained_highsintercept', 'backslash', 'backslashintercept', 'backlashintercept', 'glmintercept', 'glm']

    for name in rm:
        if name in subplot_labels: 
            print('Remvoing', name)
            subplot_labels.remove(name)
    print(subplot_labels)
    subplot_labels = [convert_model_names(lab) for lab in subplot_labels]

    print(subplot_labels)
    fig, axes = plt.subplots(len(subplot_labels), 1, figsize=figsize, constrained_layout=True)

    curr_dict = coef_dict
    i = 0 
    for meta in curr_dict.keys():
        if meta in rm: continue
        for base, base_coefs in curr_dict[meta].items():
            
            axes[i].plot(curr_dict[meta].index[start_idx:end_idx], base_coefs.values[start_idx:end_idx], label=str(base))
        i += 1


    for i in range(len(subplot_labels)):
        axes[i].set_ylim(-.5, 1.5) 
        axes[i].set_title(subplot_labels[i])  
        axes[i].grid(True)  

    axes[-1].legend()
    axes[-1].set_xlabel('Time')
    axes[0].set_ylabel('Value')  
    # fig.suptitle(f'Model Coefficients vs. Time for {exp_name} Data')
    idx = 0
    if outpath is not None:
        while os.path.exists(f'{outpath}/coefs_{exp_name}_{idx}.png'): idx += 1
        plt.savefig(f'{outpath}/coefs_{exp_name}_{idx}.png')
    plt.show()