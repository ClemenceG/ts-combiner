import pandas as pd
import os
# Durbins Watson Test from Statsmodels
import matplotlib.pyplot as plt
import .models.utils as mutils
from .res_metrics import Metrics

class Visualizations:
    """
    Abstract class for Visualizations
    """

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
        new_col = [mutils.convert_model_names(name) for name in col_names]
        print(new_col)
        ax.set_xticklabels(new_col, rotation='vertical')
        ax.set_xlabel('Models')
        ax.set_ylabel(Metrics.convert_metric_names(metric_name))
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
        subplot_labels = [mutils.convert_model_names(lab) for lab in subplot_labels]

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

import numpy as np


        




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

