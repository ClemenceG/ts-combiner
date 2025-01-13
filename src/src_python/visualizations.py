import pandas as pd
import os
# Durbins Watson Test from Statsmodels
import matplotlib.pyplot as plt
from .models.utils import convert_model_names
import numpy as np
from .metrics import convert_metric_names
import seaborn as sns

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
    custom_coloring = ['Error Durbin-Watson', 'Error Skewness', 'Max Prediction', 'Min Prediction', 'Mean Error']
    for col in custom_coloring: 
        if col in summary_df.columns:
            if col in ['Max Prediction', 'Min Prediction']:
                styled_df.set_properties(**{'background-color': 'lightgray'}, subset=[col])
                continue
            if col == 'Error Durbin-Watson':
                sub_2 = np.abs(2-summary_df[col])
                
            if col == 'Error Skewness' or col == 'Mean Error':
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
        if not os.path.exists(outpath): os.makedirs(outpath)    
        f=open(os.path.join(outpath,'errors_summary.html'),"w") 
        f.write(styled_df.to_html())
        summary_df.to_csv(os.path.join(outpath, 'errors_summary.csv'))
        f.close()
    else:
        # f=open(os.join(outpath, 'summary.html'),"w")
        # f.write(styled_df.to_html())
        # f.close()
        return styled_df
    
    return 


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
def plot_last_day(predictions, target, base_models, ylabel='BQ', out_dir=None):
    plt.figure(figsize=(20, 10))
    for model in predictions.columns:
        if model == target:
            plt.plot(predictions[target][-24:], label='True', color='black')
        elif model in base_models:
            plt.plot(predictions[model][-24:], label=model)
        else:
            plt.plot(predictions[model][-24:], label=model, linestyle='--')
    plt.legend()
    plt.title(f'{ylabel} for Last 24 Hours')
    plt.xlabel('Time (hours)')
    plt.ylabel(ylabel)
    plt.grid()
    if out_dir:
        plt.savefig(f'{out_dir}/last_day_predictions.png')
    else:
        plt.show()
    plt.close()

    
def plot_violin_ranks(mae_list, base, out_dir=None):
    ranks_df = mae_list.T.rank(axis=1, method='min', ascending=True)
    ranks_df.columns = [convert_model_names(name) for name in ranks_df.columns]

    # Reshape the DataFrame for plotting
    ranks_melted = ranks_df.melt(var_name='Model', value_name='Rank')
    ranks_melted.Rank = ranks_melted.Rank.astype(int)
    
    # Plot the violin plot
    plt.figure(figsize=(20, 8))
    sns.violinplot(x='Model', y='Rank', data=ranks_melted, density_norm='width', inner='quartile')
    # Customize the plot
    # plt.title('Frequency of Model Rankings Over all Validation Periods')
    plt.xlabel('Model')
    plt.ylabel('Rank per Day (1 = Best)')
    plt.xticks(rotation=45)
    plt.grid()

    plt.tight_layout()
    if out_dir:    plt.savefig(f'{out_dir}{base}_ranks.png')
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
    else: plt.show()
    plt.close()



## Coefficients
def plot_one_experiment_coefs(coefs, path=None, intercept=False, legend=True):
    plt.figure(figsize =(30, 10))
    cols = coefs.columns
    if 'date' in cols:
        coefs = coefs.drop('date', axis=1)
        
    if intercept:
        plt.plot(coefs)
        plt.title('Model Coefficients Intercepts')
        if path: path = os.path.join(path, 'plot_coef_intercept.png')

    else:
        cols = cols.drop('intercept')
        
        plt.plot(coefs.drop('intercept', axis=1))
        plt.title('Model Coefficients without Intercepts')
        if path: path = os.path.join(path, 'plot_coef_no_intercept.png')
    plt.xticks(rotation=45)
    plt.ylim(-0.5, 0.9)
    plt.tight_layout()
    cols = [convert_model_names(col) for col in cols if col != 'date']
    if legend: 
        plt.legend(cols)
    # plt.title('Model Coefficients without Intercepts')

    if path:
        print('Saving to ', path)
        plt.savefig(path)
    else: plt.show()
    plt.close()



def plot_coefs_vs_time_combined(coefs, exp_name, base_models, start_idx=0, end_idx=-1, figsize=(25, 30), drop_cols=[], 
                                legend=True,
                                outpath=None):

    
    # subplot_labels = [k for k in coef_dict.keys()]
    subplot_labels = list(coefs.index.unique())


    # rm = ['GLM with Gaussian Link', 'GLM with Gaussian Link Intercept', 'PCA + Regression_tuned', 'Ridge Regression_tuned']

    for name in drop_cols:
        if name in subplot_labels: 
            print('Remvoing', name)
            subplot_labels.remove(name)
    subplot_labels = [convert_model_names(lab) for lab in subplot_labels]
    # print('Plotting ', subplot_labels, '...')

    fig, axes = plt.subplots(len(subplot_labels), 1, figsize=figsize, constrained_layout=True)



    for i in range(len(subplot_labels)):
        axes[i].set_ylim(-.25, 1) 
        # axes[i].set_ylim(-0.25, .3)
        axes[i].set_title(subplot_labels[i])  
        axes[i].grid(True)  

    i = 0
    for meta in subplot_labels:
        if meta in drop_cols: continue
        # print(f'Plotting {meta}...')
#         if meta in ['Ridge Regression (075 lambda, Intercept)', 'Ridge Regression (07 lambda, Intercept)','Ridge Regression (05 lambda, Intercept)',
# 'Ridge Regression (1 lambda, Intercept)',
# 'Ridge Regression_tuned']:
#             axes[i].set_ylim(-200, 2000)
        curr_coefs = coefs.loc[meta,:]
        dates = coefs.loc[meta, 'date'][start_idx:end_idx]

        # print(type(curr_coefs))
        for col in base_models:
            base_coefs = curr_coefs.loc[:, col]
            if np.sum(base_coefs) == 0: continue

            axes[i].plot(dates,base_coefs.values[start_idx:end_idx],  label=convert_model_names(col))
        i += 1
        

    axes[-1].legend()
    axes[-1].set_xlabel('Time')
    axes[0].set_ylabel('Value')  
    # fig.suptitle(f'Model Coefficients vs. Time for {exp_name} Data')
    idx = 0
    
    if outpath is not None:
        while os.path.exists(f'{outpath}/coefs_{exp_name}_{idx}.png'): 
            idx += 1
        plt.savefig(f'{outpath}/coefs_{exp_name}_{idx}.png')
    else: plt.show()
    plt.close()

def plot_coefs_vs_time_each(coefs, exp_name, base_models, start_idx=0, end_idx=-1, drop_cols=[], figsize=(25, 5), outpath=None):


    subplot_labels = list(coefs.index.unique())
    # rm = ['simple_avg', 'lin_constrained_highsintercept', 'backslash', 'backslashintercept', 'backlashintercept', 'glmintercept', 'glm']

    for name in drop_cols:
        if name in subplot_labels: 
            print('Remvoing', name)
            subplot_labels.remove(name)
    subplot_labels = [convert_model_names(lab) for lab in subplot_labels]

    # fig, axes = plt.subplots(len(subplot_labels), 1, figsize=figsize, constrained_layout=True)
    for meta in subplot_labels:
        if meta in drop_cols: continue

        plt.figure(figsize=figsize)
        max_val, min_val = 0, 0
        curr_coefs = coefs.loc[meta, :]
        dates = curr_coefs.date[start_idx:end_idx]
        for base in base_models:          
            base_coefs = curr_coefs.loc[:, base].values[start_idx:end_idx]  
            plt.plot(dates, base_coefs, label=convert_model_names(base))

            if base != 'Intercept':
                max_val = max(max_val,base_coefs.max())
                min_val = min(min_val, base_coefs.min())
            # plt.set_title(f'{convert_model_names(meta)} {base}')
        
        plt.ylim(min_val -.25, max_val + .25) 
        plt.title(f'{convert_model_names(meta)} {base}')  
        plt.grid(True)  
        plt.legend()
        plt.xlabel('Time')

        plt.ylabel('Value')  

        if outpath is not None:
            idx = 0
            while os.path.exists(f'{outpath}/coefs_{exp_name}_{meta}_{base}.png'): 
                idx += 1
            plt.savefig(f'{outpath}/coefs_{exp_name}_{meta}_{base}.png')
        else: plt.show()
        plt.close()




def process_for_plot(dict):
    df = pd.DataFrame(dict).T
    df.sort_index(inplace=True)
    return df



def select_plot_data(res_summary, testing=None, ENS_MODELS=None, best_base=None):
    mse_summary, std_summary = {}, {}
    mae_summary = {}

    for k, v in res_summary.items():
        if testing == 'nb_models':
            kn = k.split('m')[1].split('')[0]
            title = 'Number of Models'
        elif testing == 'adap':
            kn = k.split('/')[0]
            title='Adaptive Update Parameter'
        elif testing == 'step' :
            kn = k.split('_')[-2]
            title = 'Step'
        elif testing == 'split_day':
            kn = k.split('_')[-1]
            title = 'Split Day'
        elif testing == 'train_window':
            kn = int(k.split('_')[-3])
            title = 'Train Window'
        else:
            kn = k
            title = 'Multiple Factors'
        
        mse_summary[kn] = v['sqr_error_mean']
        std_summary[kn] = v['sqr_error_std']
        mae_summary[kn] = v['abs_error_mean']

    mse_summary = process_for_plot(mse_summary)
    std_summary = process_for_plot(std_summary)
    mae_summary = process_for_plot(mae_summary)
    mse_summary= mse_summary[ENS_MODELS+best_base]
    mae_summary= mae_summary[ENS_MODELS+best_base]

    return mse_summary, std_summary, mae_summary, title

def plot_mae(mae_summary, std_summary, title, testing, out_dir):
    sns.set(style='whitegrid')
    plt.figure(figsize=(14, 7))
    plt.plot(mae_summary, marker='o', label=mae_summary.columns)

    # for k in mse_summary.columns:
    #     plt.errorbar(mse_summary.index, mse_summary[k], yerr=std_summary[k], fmt='o-')

    # plt.ylim(30000, 100000)
    plt.xlabel(title)
    plt.ylabel('Mean Square Error')
    plt.legend(title='Combination Models')
    plt.tight_layout()

    plt.savefig(f'{out_dir}/{testing}.png')
    # plt.show()

def ranking_violin_plot(mse_summary, testing, out_dir):
    mse_list = mse_summary
    ranks_df = mse_list.T.rank(axis=1, method='min', ascending=True)
    # print(ranks_df)
    # Reshape the DataFrame for plotting
    ranks_melted = ranks_df.melt(var_name='Model', value_name='Rank')
    # print(ranks_melted.columns)
    ranks_melted.Rank = ranks_melted.Rank.astype(int)
    # Plot the violin plot
    plt.figure(figsize=(20, 8))
    # sns.violinplot(x='Model', y='Rank', data=ranks_melted, scale='width', inner='quartile')
    sns.violinplot(x='Model', y='Rank', data=ranks_melted, density_norm='width', inner='quartile')
    # Customize the plot
    plt.title('Frequency of Hyperparameter Rankings Over all Validation Periods')
    plt.xlabel('Hyperparameter')
    plt.ylabel('Rank (1 = Best)')
    plt.xticks(rotation=90)

    plt.tight_layout()

    plt.savefig(f'{out_dir}/{testing}_ranks.png')
    # plt.show()
    plt.close()

def plot_violin_ranking(mae_list, out_dir=None):
    ranks_df = mae_list.T.rank(axis=1, method='min', ascending=True)

    # Reshape the DataFrame for plotting
    ranks_melted = ranks_df.melt(var_name='Model', value_name='Rank')
    ranks_melted.Rank = ranks_melted.Rank.astype(int)

    # Plot the violin plot
    plt.figure(figsize=(20, 8))
    sns.violinplot(x='Model', y='Rank', data=ranks_melted, density_norm='width', inner='quartile')

    # Customize the plot
    plt.xlabel('Model')
    plt.ylabel('Rank (1 = Best)')
    plt.title('Violin Plot of Model according to MAE per Step')
    plt.xticks(rotation=90)

    plt.tight_layout()
    if out_dir:    
        plt.savefig(os.path.join(out_dir, 'ranking_performance.png'))             
    else: plt.show()
    plt.close()

    
def plot_average_over_step(errors, target, models, step, out_dir=None):
    # abs_errors = apply_metrics_to_df(test_results,test_results[target], models, metrics={'abs_error': calculate_abs_error})
    abs_error_cols = [col for col in errors.columns if 'abs_error'==col[-9:]]
    # print(abs_error_cols)
    abs_errors = errors.loc[:, abs_error_cols]
    abs_errors.drop([target]+models+[f'M{n}_abs_error' for n in range(2, 21) if n !=4], axis=1, inplace=True, errors='ignore')
    abs_errors['step_div'] = [idx % step for idx in range(abs_errors.shape[0])]
    abs_errors = abs_errors.groupby('step_div').mean()
    # print(abs_errors.columns, abs_errors.index)

    
    abs_errors.columns = [name[:-10] for name in abs_errors.columns]
    abs_errors.shape
    plt.figure(figsize=(20, 10))
    plt.plot(abs_errors, label=abs_errors.columns)
    plt.title("Average Absolute Error over Training Step")

    plt.legend()
    if out_dir: plt.savefig(os.path.join(out_dir, 'mean_perf_over_step.png'))
    else: plt.show()
    plt.close()
    return abs_errors