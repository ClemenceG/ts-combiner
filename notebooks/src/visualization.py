import pandas as pd
import os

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
    summary = pd.DataFrame(df.describe())
    pres_summary = (
        summary.style.background_gradient()
        .set_table_attributes("style = 'display: inline'")
        .set_caption("Statistics of the Dataset")
        .set_table_styles([{"selector": "caption", "props": [("font-size", "16px")]}])
    )
    display(pres_summary)
    return summary.drop("count", axis=0)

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
    
metrics = {
    'error': calculate_error,
    'abs_error': calculate_abs_error,
    'sqr_error': calculate_sqr_error,
    'ap_error': calculate_abs_percent_error,
    'above_700': [700, calculate_above_threshold],
    'above_900': [900, calculate_above_threshold]
}

def apply_metrics_to_df(df, target_column, model_columns, metrics=metrics):

    results = df.copy()
    curr = {}
    for col in model_columns:
        try:
            for metric_name, metric_func in metrics.items():
                if isinstance(metric_func, list):  # For threshold-based metrics
                    threshold, func = metric_func
                    curr[f'{col}_{metric_name}'] = func(results[target_column], results[col], threshold)
                else:
                    curr[f'{col}_{metric_name}'] = metric_func(results[target_column], results[col])
        except:
            print(f'Error calculating metrics for {col}')
            continue
    curr = pd.DataFrame(curr)
    results = pd.concat([results, curr], axis=1)
    return results



def summarize_metrics(df, model_columns, metrics = ['error', 'abs_error', 'sqr_error','ap_error','above_700', 'above_900'], 
                      threshold_suffixes=['above_'], error_suffix='error'):
    summary = {}
    N = df.shape[0]

    for col in model_columns:
        summary[col] = {}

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
                    print(f'Pass {metric_col}')
                    continue
                print(f'Processing {metric_col}')
                
                # Threshold Metrics
                if any(metric_name.startswith(suffix) for suffix in threshold_suffixes):
                    frequency = df[metric_col].sum()
                    summary[col][metric_name + '_frequency'] = frequency/N

                # Error Metrics
                elif metric_name.endswith(error_suffix):
                    quantiles = df[metric_col].quantile([0.25, 0.5, 0.75]).to_dict()
                    summary[col].update({f'{metric_name}_quantile_{k}': v for k, v in quantiles.items()})
                    
                    mean = df[metric_col].mean()
                    std = df[metric_col].std()
                    summary[col][metric_name + '_mean'] = mean
                    summary[col][metric_name + '_std'] = std

                # Non-Threshold Non-Error Metrics
                else:
                    mean = df[metric_col].mean()
                    std = df[metric_col].std()
                    summary[col][metric_name + '_mean'] = mean
                    summary[col][metric_name + '_std'] = std

    # Convert summary dictionary to a DataFrame for better readability
    summary_df = pd.DataFrame.from_dict(summary, orient='index')

    return summary_df

def display_summary(summary_df, drop_columns = [], classifying='') -> None:
    if len(drop_columns) != 0:
        for key_word in drop_columns:
            to_keep = summary_df.columns.drop(list(summary_df.filter(regex='.*'+key_word+'.*')))
            summary_df = summary_df[to_keep]
    if classifying != '':  summary_df = summary_df.sort_values(by=[classifying], axis=0)
    summary_df = (
        summary_df.style.background_gradient()
        .set_table_attributes("style = 'display: inline'")
        .set_caption("Statistics of the Dataset")
        .set_table_styles([{"selector": "caption", "props": [("font-size", "16px")]}])
    )
    #     display(pres_summary)
    return display(summary_df)