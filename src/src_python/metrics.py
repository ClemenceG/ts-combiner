import numpy as np
import pandas as pd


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

def calculate_underperformance(base_errs, predicted):
    return np.maximum(predicted - base_errs, 0)

def calculate_overperformance(base_errs, predicted):
    return np.maximum(base_errs - predicted, 0)

def calculate_times_underperformed(base_errs, predicted):
    return predicted > base_errs 

def calc_mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def calc_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def calc_rmse(y_true, y_pred):
    return np.sqrt(np.mean(np.square(y_true - y_pred)))

def calc_mse(y_true, y_pred):
    return np.mean(np.square(y_true - y_pred))

def calc_all(y_true, y_pred):
    res = [calc_mape(y_true, y_pred), calc_mae(y_true, y_pred), calc_rmse(y_true, y_pred), calc_mse(y_true, y_pred)]
    return res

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
    
from .models import utils
from statsmodels.stats.stattools import durbin_watson
 
    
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
                        up = curr_df[metric_col].max()
                        low = curr_df[metric_col].min()
                        
                        assert std**2 <= (up - mean) * (mean - low)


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

