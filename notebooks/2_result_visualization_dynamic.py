#!/usr/bin/env python
# coding: utf-8

# 
# - Corrélation matrix between performance and coefficient
# - Diversification Gain from combination, x, y = coefficient; z= error variation
# - Diversification gain, x,y = coefficient; z = error
# 

# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime as dt
import os
import plotly.graph_objects as go
get_ipython().run_line_magic('pwd', '')
# %cd elec-model-weighting/
# %cd ../


# In[3]:


from src.visualization import summarize_df, summarize_metrics, apply_metrics_to_df, display_summary
from src.res_metrics import calculate_error, calculate_abs_error, calculate_sqr_error, calculate_above_threshold, calculate_abs_percent_error
# from src.data.visualization import ModelData

from src.result_utils import load_results, read_coefs


# In[4]:


RES_DIR = '../results/'
TARGET_COLUMN = 'BQ'

folder_names = os.listdir(RES_DIR)
folder_names.remove('synthetic_data_results')
print(folder_names)


# In[5]:


folder_idx = -2
folder_path = os.path.join(RES_DIR, folder_names[folder_idx])
res_files =  ['python_results.csv', 'julia_results.csv'] #
if int(folder_path.split('_')[-1]) == 0:
    nb_splits = 0
else: nb_splits = 24 // int(folder_path.split('_')[-1])

print('Folder path, nb of hours in a split:', folder_path, nb_splits)


# In[6]:


results_combined = load_results(folder_names, RES_DIR)


# In[7]:


results_combined['20m_0_0_0']


# In[8]:


base_ens = ['backslash', 'glm', 'linear_constrained', 'qr_decomposition', 'lasso', 'coorddescent', 'ridge', 'simple_avg', 'pcr'] # ['Ridge'] # ['ens_method']
ENS_MODELS =  set(base_ens)
OG_MODELS = results_combined['20m_0_0_0'].columns.to_list()
OG_MODELS = [col for col in results_combined['20m_0_0_0'].columns.to_list() if not('date' in col)]
print(OG_MODELS)
for ens in base_ens:
    for model in OG_MODELS:
        # print('Checking:', model)
        # print('Ens:', ens)
        # print(ens in model)
        if ens in model:
            print('Removing:', model)
            OG_MODELS.remove(model)
            ENS_MODELS.add(model)

ENS_MODELS.add('pcr')      
ENS_MODELS.add('backlashintercept')
ENS_MODELS.add('qr_decompositionintercept')
ENS_MODELS.add('lin_constrained_highsintercept')
ENS_MODELS.add('lin_constrained_highs')

ENS_MODELS = list(ENS_MODELS) 
OG_MODELS.remove(TARGET_COLUMN)
OG_MODELS.remove('pcr')
OG_MODELS.remove('backlashintercept')
# OG_MODELS.remove('qr_decompositionintercept')
OG_MODELS.remove('lin_constrained_highsintercept')
OG_MODELS.remove('lin_constrained_highs')

print(OG_MODELS)
print(ENS_MODELS)


# In[9]:


test_model = '20m_24_48_0'
v_s = results_combined[test_model]
print(v_s.columns)
v_s.shape


# ## Metrics

# In[10]:


# Check for missing values
v_s.columns[v_s.isna().sum() > 0]


# In[11]:


# Assuming `df` is your DataFrame, `target_column` is your target column name,
# and `model_columns` contains the names of your model prediction columns

metrics = {
    'error': calculate_error,
    'abs_error': calculate_abs_error,
    'sqr_error': calculate_sqr_error,
    'ap_error': calculate_abs_percent_error,
    'above_700': [700, calculate_above_threshold],
    'above_900': [900, calculate_above_threshold]
}

# Apply the metrics to the DataFrame
errors = apply_metrics_to_df(v_s, TARGET_COLUMN, OG_MODELS+ENS_MODELS, metrics)
print(list(errors.columns))
errors_summary = summarize_metrics(errors, OG_MODELS+ENS_MODELS)
# results_combined = {k: apply_metrics_to_df(res, TARGET_COLUMN, OG_MODELS+ENS_MODELS, metrics) for k,res in v_s.items()}
# results_combined


# ### Display Table

# In[12]:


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


# In[13]:


display_summary(errors_summary, drop_columns=['quantile'], classifying='abs_error_mean')


# In[14]:


metrics.keys()-set('error')


# In[15]:


sum_metrics = list(metrics)
# sum_metrics.remove("error")

# res_summary = summarize_metrics(results,ENS_MODELS, sum_metrics)
# display_summary(res_summary, ["quantile"])
res_summary = {}
for k, res in results_combined.items():
    print(f'Summary of {k}:')
    curr_errors = apply_metrics_to_df(res, TARGET_COLUMN, OG_MODELS+ENS_MODELS, metrics)
    res_summary[k] = summarize_metrics(curr_errors,ENS_MODELS, sum_metrics)
    print(res_summary[k])
    display_summary(res_summary[k], ["quantile"], classifying='abs_error_mean')


# ### Violin Plots

# In[16]:


def vplot_metric(df, metric_name, model_list):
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
    ax.set_xticklabels(col_names, rotation='vertical')
    ax.set_xlabel('Models')
    ax.set_ylabel(metric_name)
    return ax


# In[17]:


vplot_metric(errors, 'abs_error', ENS_MODELS)


# ### Best Models - Combined

# In[18]:


res_summary['20m_0_0_0'].columns


# In[19]:


best_res = {''+k+'_'+res['abs_error_mean'].idxmin(): res.loc[res['abs_error_mean'].idxmin(), :] for k, res in res_summary.items()}


# In[20]:


display_summary(pd.DataFrame(best_res).T, ["quantile"], classifying='abs_error_mean')


# ### Best Model - per hour vs normal

# In[88]:


# for k in best_res.keys():
#     # _, model = k.split('_')
#     fn, _, model = k.rpartition('_')
#     if model=='avg' or model=='constrained' or model=='decomposition' or model=='regression':
#         fn, _, model1 = fn.rpartition('_')
#         model = model1+'_'+model
#     print(fn, model)
splits = [('20m_0_0_0', '20m_0_0_6'), ('20m_24_48_6', '20m_24_48_6')]
split = splits[1]
df = results_combined[split[0]]
df['group_hr'] = df.index.hour.astype(int) // int(6)
print('Group Hour Value Count', group_hr.value_counts())
dfs_not = [df[group_hr == i] for i in range(int(24/int(6)))]

df = results_combined[split[1]]
df['group_hr'] = df.index.hour.astype(int) // int(6)
print('Group Hour Value Count', group_hr.value_counts())
dfs_split = {i : df[group_hr == i] for i in range(int(24/int(6)))}
    # print(results_combined[k]
# list(dfs_split[0].columns)


# In[122]:


for df in [dfs_not, dfs_split]:
    for df_ in df:
        gp = pd.concat([pd.DataFrame(df_.index.hour, columns=['date'], index=df_.index), df_.loc[:, 'linear_constrained_abs_error']],axis=1).drop_index(axis=0)
        print(gp.head())
        print(gp.groupby('hour').apply(abs).mean().shape)
        print(gp.date.unique)
        fig = plt.figure()
        # print(list(df_.columns))
        plt.plot(df_['linear_constrained_abs_error'], range(6), label='linear_constrained')
        plt.show()


# plt.xlim(0,18000)
# plt.ylim(0,30)


# # Coefficients

# In[32]:


# coef_dfs = {}
# for fn in os.listdir(folder_path):
#     print(fn)
#     print(fn.split('_'))
#     if 'results' in fn: pass
#     idx, model = fn.split('_')[0], fn.split('_')[1]
#     if not(model in coef_dfs.keys()):
#         print('List being made')
#         coef_dfs[model] = [None]*nb_splits
#     print(int(idx))
#     coef_dfs[model][int(idx)] = pd.read_csv(os.path.join(folder_path,fn), index_col='date')
#     try:
#         coef_dfs[fn[:-10]].drop(labels="Unnamed: 0", axis=1, inplace=True)
#         print('Dropped Unnamed')
#     except KeyError as e:
#         print("No Unnamed: 0 col")
# coef_dfs.keys()


coef_dict = {}
# models = ['m'+str(i) for i in range(1, 21)]
models = ['m'+str(i) for i in range(1, 3)]
for fn in  os.listdir(RES_DIR):
    if fn == 'synthetic_data_results': continue

    curr_fold = os.path.join(RES_DIR, fn)
    print('Folder path:', curr_fold)
    # print(fn)
    # if int(folder_path.split('_')[-1]) == 0:
    #     nb_splits = 1
    # else: nb_splits = 24 // int(folder_path.split('_')[-1])
    # print('Nb of splits:', nb_splits)
    coef_dict[fn], col_names = read_coefs(curr_fold, models)

    print('Folder path, nb of hours in a split:', folder_path, nb_splits)
# print(coef_dfs['lasso'].shape)


# In[34]:


# for model, l in coef_dict.items():
#     print(model)
#     coef_dict[model] = pd.concat(l, axis=0)
coef_dict[test_model].keys()


# In[25]:


coef_summ = summarize_metrics(coef_dict[test_model], OG_MODELS+ENS_MODELS, list(metrics.keys()))
coef_summ.shape
# display_summary(coef_summ)


# In[35]:


import plotly.express as px
# df = px.data.stocks()
curr_model = 'lasso'
fig = px.line(coef_dict[curr_model], x=coef_dict[curr_model].index, y=coef_dict[curr_model].columns,
              title='')
fig.update_xaxes(
    dtick="M1",
    tickformat="%b\n%Y")
fig.show()


# In[ ]:




