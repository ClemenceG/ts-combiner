import pandas as pd
import os
# Durbins Watson Test from Statsmodels
from statsmodels.stats.stattools import durbin_watson
import matplotlib.pyplot as plt

def plot_coefs_vs_time_combined(coef_dict, exp_name, start_idx=0, end_idx=-1, figsize=(25, 30), outpath=None):


    subplot_labels = [k for k in coef_dict.keys()]
    rm = ['simple_avg', 'lin_constrained_highsintercept', 'backslash', 'backslashintercept', 'backlashintercept', 'glmintercept', 'glm']

    for name in rm:
        if name in subplot_labels: 
            print('Remvoing', name)
            subplot_labels.remove(name)
    subplot_labels = [convert_model_names(lab) for lab in subplot_labels]

    fig, axes = plt.subplots(len(subplot_labels), 1, figsize=figsize, constrained_layout=True)

    curr_dict = coef_dict
    i = 0 
    for meta in curr_dict.keys():
        if meta in rm: continue
        for base, base_coefs in curr_dict[meta].items():
            
            axes[i].plot(curr_dict[meta].index[start_idx:end_idx], base_coefs.values[start_idx:end_idx], label=str(base))
        i += 1


    for i in range(len(subplot_labels)):
        axes[i].set_ylim(-.25, 1.25) 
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
    return calculate_abs_error(actual, predicted)/actual  

def calculate_relative_mae(base_errs, ens_mse):
    return ens_mse - base_errs

# def calculate_overperformance(base_errs, predicted):
#     return np.abs(np.maximum(base_errs - predicted, 0))

def calculate_times_underperformed(base_errs, predicted):
    return predicted > base_errs

metrics = {
    'error': calculate_error,
    'abs_error': calculate_abs_error,
    'sqr_error': calculate_sqr_error,
    'ap_error': calculate_abs_percent_error,
    'above_700': [700, calculate_above_threshold],
    'above_900': [900, calculate_above_threshold],
    'relative_mae': calculate_relative_mae,
    # 'overperformance': calculate_overperformance,
    # 'times_underperformed': calculate_times_underperformed,
    # 'median_absolute_error': median_absolute_error,
}

def apply_and_summarize_metrics(results_combined, target, base_models, ens_models, step, metrics=metrics):
    errors = apply_metrics_to_df(results_combined, target, base_models, ens_models, metrics)
    errors_summary = summarize_metrics(errors, base_models, ens_models, step, metrics)

    return metrics, errors, errors_summary


def apply_metrics_to_df(df, target,  base_models, ens_models, metrics=metrics):
    results = df.copy()
    curr = {}
    true_ens_models = [mod for mod in ens_models if mod in results.columns]
    model_columns = base_models + true_ens_models
    for col in model_columns:
        try:
            for metric_name, metric_func in metrics.items():
                if metric_name in ['relative_mae']: continue
                if isinstance(metric_func, list):  # For threshold-based metrics
                    threshold, func = metric_func
                    curr[f'{col}_{metric_name}'] = func(target, results[col], threshold)
                else:
                    curr[f'{col}_{metric_name}'] = metric_func(target, results[col])
        except:
            print(f'Error calculating metrics for {col}')
            continue
    curr = pd.DataFrame(curr)
    results = pd.concat([results, curr], axis=1)

    if 'abs_error' not in metrics.keys(): return results

    curr_abs_base = curr[[mod + '_abs_error' for mod in base_models]]
    mse_base = curr_abs_base.columns.tolist()[curr_abs_base.mean().argmin()]

    curr_abs_ens = curr[[mod + '_abs_error' for mod in true_ens_models]]
    mse_ens = curr_abs_ens.columns.tolist()[curr_abs_ens.mean().argmin()]

    best_base_errs = curr[[mod + '_abs_error' for mod in base_models]].min(axis=1)
    best_ens_errs = curr[[mod + '_abs_error' for mod in true_ens_models]].min(axis=1)
    comparitive = {}
    

    for col in model_columns:

        try:
            for metric_name in ['relative_mae']:
                if metric_name in metrics.keys():
                    func = metrics[metric_name] 
                    # if col in true_ens_models and f'{col}_abs_error' in curr.columns:
                    comparitive[f'{col}_{metric_name}'] = func(best_base_errs, curr[f'{col}_abs_error'])
                    comparitive[f'{col}_lowest_mse_{metric_name}'] = func(curr[mse_base], curr[f'{col}_abs_error'])
                    # elif col in base_models and f'{col}_abs_error' in curr.columns:
                    #     # print('Base:', col)
                    #     comparitive[f'{col}_{metric_name}'] = [0]*results.shape[0]
                    #     comparitive[f'{col}_lowest_mse_{metric_name}'] = func(curr[mse_base], curr[f'{col}_abs_error'])
                    # else:
                    #     print(f'{col} not in results')
        except:
            # print(f'Error calculating metrics for {col}')
            continue
    
    results = pd.concat([results, pd.DataFrame(comparitive)], axis=1)
   
    return results




def summarize_metrics(df, base_models, ens_models, step=0, metrics = ['error', 'abs_error', 'sqr_error','ap_error','above_700', 'above_900', 'relative_mae', 'lowest_mse_relative_mae'], 
                      threshold_suffixes=['above_'], error_suffix='error'):
    model_columns = base_models + ens_models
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
            

            for metric_col in df.columns:
                if metric_col == col or 'date' in metric_col or metric_col not in curr_df.columns:
                    # print(f'Pass {metric_col}')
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
                        summary[col][metric_name + '_frequency'] = frequency/N

                    # Error Metrics
                    elif metric_name.endswith(error_suffix):
                        quantiles = curr_df[metric_col].quantile([0.25, 0.5, 0.75]).to_dict()
                        summary[col].update({f'{metric_name}_quantile_{k}': v for k, v in quantiles.items()})
                        
                        mean = curr_df[metric_col].mean()
                        std = curr_df[metric_col].std()
                        summary[col][metric_name + '_mean'] = mean
                        summary[col][metric_name + '_std'] = std
                        # Calculate Median
                        median = curr_df[metric_col].median()
                        summary[col][metric_name + '_median'] = median
                        summary[col][metric_name + '_max'] = curr_df[metric_col].max()
                    
                        
                        if metric_name == 'error':
                            # Calculate Skewness
                            skewness = curr_df[metric_col].skew()
                            summary[col][metric_name + '_skewness'] = skewness                    
                            # Durbin-Watson Test
                            # durbin_watson_metric = durbin_watson(curr_df[metric_col])
                            # summary[col][metric_name + '_durbin_watson'] = durbin_watson_metric

                    elif metric_name.endswith('relative_mae'):
                        if metric_name == 'relative_mae': compared_to = 'Dynamic Best Base Model'
                        else: compared_to = 'Lowest MSE Base Model'

                        improvement_col_name = 'Improvement Ratio' + ' (' + compared_to + ')'
                        if summary[col].get(improvement_col_name) is None:
                            # print(f'Improvement Ratio not found for {metric_col}')
                            # print(f'col')
                            summary[col][improvement_col_name] = (curr_df[col+'_'+metric_name] < 0).sum() / step
                            same = (curr_df[col+'_'+metric_name] == 0).sum()
                            tot_overperformance = curr_df[col+'_'+metric_name].apply(lambda x: abs(x) if x < 0 else 0).sum()
                            tot_underperformance = curr_df[col+'_'+metric_name].apply(lambda x: x if x > 0 else 0).sum()
                            # print(same)
                            # print(summary[col][improvement_col_name], tot_underperformance, tot_overperformance)
                            if summary[col][improvement_col_name] == 0 and same != step:
                                
                                summary[col][f'Mean Underperformance MAE ({compared_to})'] = tot_underperformance / (step-same)
                                summary[col][f'Mean Overperformance MAE ({compared_to})'] = 0 
                            elif summary[col][improvement_col_name] == 0 and same == step:
                                summary[col][f'Mean Underperformance MAE ({compared_to})'] = 0
                                summary[col][f'Mean Overperformance MAE ({compared_to})'] = 0
                            elif summary[col][improvement_col_name] == 1:
                                summary[col][f'Mean Underperformance MAE ({compared_to})'] = 0
                                summary[col][f'Mean Overperformance MAE ({compared_to})'] = tot_overperformance / step
                            else:
                                summary[col][f'Mean Underperformance MAE ({compared_to})'] = tot_underperformance / (step*(1-summary[col][improvement_col_name]) - same)
                                summary[col][f'Mean Overperformance MAE ({compared_to})'] = tot_overperformance / (step*summary[col][improvement_col_name])
                            # print(summary[col][improvement_col_name], summary[col][f'Mean Underperformance MAE ({compared_to})'], summary[col][f'Mean Overperformance MAE ({compared_to})'])
                        
                    # Non-Threshold Non-Error Metrics
                    else:
                        mean = curr_df[metric_col].mean()
                        std = curr_df[metric_col].std()
                        summary[col][metric_name + '_mean'] = mean
                        summary[col][metric_name + '_std'] = std
            

        summary_df = pd.DataFrame.from_dict(summary, orient='index')
        summary_df = summary_df.reset_index().rename(columns={'index': 'Model'})
        summary_df = summary_df.set_index('Model')
        combined_summary.append(summary_df)

    if len(combined_summary) == 1:
        return combined_summary[0]
    return combined_summary




def custom_coloring_func(series, col, min_val, max_val):    
    # Normalize the series
    if min_val == max_val:
        return ['background-color: white'] * len(series)
    if col == 'Error Durbin-Watson':
        normalized_vals = (np.abs(2 - series) - min_val) / (max_val - min_val)
    elif col[:17] == 'Improvement Ratio' or col[:20] == 'Mean Overperformance':
        normalized_vals = (max_val-series) / (max_val - min_val)
    else:
        normalized_vals = (np.abs(series) - min_val) / (max_val - min_val)
    # Generate color for each value
    colors = [
        f'background-color: rgb({int(min((255 * (1-val)), 255) - 30)}, {int(min((255 * (1-val)), 255)) - 30}, 255)' 
        for val in normalized_vals
    ]
    return colors

def display_summary(summary_df, drop_columns=['quantile'], classifying='abs_error_mean', outpath=None, custom_coloring=['Error Durbin-Watson', 'Error Skewness', 'Improvement Ratio', 'Mean Overperformance MAE (Lowest MSE Base Model)', 'Mean Overperformance MAE (Dynamic Best Base Model)']) -> None:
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
    
    if classifying != '':
        summary_df = summary_df.sort_values(by=[classifying], axis=0)

    summary_df.dropna(axis=1, how='any', inplace=True)
    summary_df.dropna(axis=0, how='any', inplace=True)
    
    custom_coloring = [convert_metric_names(name) for name in custom_coloring]
    summary_df.index = [convert_model_names(name) for name in summary_df.index]
    summary_df.columns = [convert_metric_names(name) for name in summary_df.columns]
    summary_df = summary_df[~(summary_df.index.duplicated(keep='last'))]
    # Apply custom coloring if specified
    styled_df = summary_df.style
    # print(summary_df.index)
    if custom_coloring:
        for col in custom_coloring:
            if col in ['Improvement Ratio', 'Mean Overperformance MAE (Lowest MSE Base Model)', 'Mean Overperformance MAE (Dynamic Best Base Model)']:
                for sum_col in summary_df.columns:
                    if col in sum_col:
                        sub_2 = summary_df[sum_col]
                        min_val = sub_2.min()
                        max_val = sub_2.max()
                        styled_df.apply(custom_coloring_func, subset=[sum_col], axis=1, col=sum_col, min_val=min_val, max_val=max_val)
            if col in summary_df.columns:
                if col == 'Error Durbin-Watson':
                    sub_2 = np.abs(2-summary_df[col])
                if col == 'Error Skewness':
                    sub_2 = np.abs(summary_df[col])
                
                min_val = sub_2.min()
                max_val = sub_2.max()
                styled_df.apply(custom_coloring_func, subset=[col], axis=1, col=col, min_val=min_val, max_val=max_val)

    # Apply gradient coloring for all other columns^
    for col in summary_df.columns:
        if col not in custom_coloring and col[:17] not in custom_coloring:
            col_min = np.abs(summary_df[col].min())
            col_max = np.abs(summary_df[col].max())
            styled_df.apply(custom_coloring_func, subset=[col], axis=1, min_val=col_min, max_val=col_max, col=col)

    styled_df = (
        styled_df.set_table_attributes("style = 'display: inline'")
        .set_caption("Statistics of the Dataset")
        .set_table_styles([{"selector": "caption", "props": [("font-size", "16px")]}])
    )
    
    if outpath:
        f=open(outpath,"w") 
        f.write(styled_df.to_html())
        f.close()
    else:
        return display(styled_df)
    
    return 