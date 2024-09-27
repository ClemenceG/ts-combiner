from data_utils import read_raw_data_csv, split_train_test
from res_utils import apply_and_summarize_metrics, display_summary, read_results
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib.backends.backend_pdf import PdfPages


def add_dates(df):
    
    is_weekend = df.index.weekday >= 5
    df['is_weekend'] = is_weekend
    df['day_of_week'] = df.index.weekday
    df['hour'] = df.index.hour
    df['day'] = df.index.day
    df['month'] = df.index.month

    return df

def plot_correlation_matrix(corr_matrix, title=None):
    mask = np.tril(np.ones_like(corr_matrix, dtype=bool))
    np.fill_diagonal(mask, False)
    plt.figure(figsize=(16, 20))
    st = time.process_time()
    corr_plot  = sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='Reds', fmt='.3f', 
                linewidths=0.5, vmin=0, vmax=1).figure
    print(f"Time taken to generate correlation plot: {time.process_time()-st}")
    if title is not None:
        corr_plot.suptitle(title)
    else: 
        corr_plot.suptitle('Correlation Matrix')
    plt.close()
    return corr_plot


def generate_pairplot(df, path=None, pdf=None, target='BQ'):
    st = time.process_time()
    print(f"Time: {st}")
    pp = sns.pairplot(df.sample(1000), hue=target, palette='coolwarm', height=2.5).fig
    et = time.process_time()
    print(f"Time taken to generate pairplot: {et-st}")
    pp.suptitle(f'Pairplot of Data with {target} as hue (1000 samples)')
    plt.close()
    return pp

import time
def generate_pairplot_error(df, path=None, pdf=None):
    st = time.process_time()
    print(f"Time: {st}")
    pp = sns.pairplot(df.sample(1000), height=2.5).fig
    et = time.process_time()
    print(f"Time taken to generate pairplot error: {et-st}")
    pp.suptitle('Pairplot of Errors (1000 samples)')
    plt.close()
    return pp

def group_by_(df, group, models):
    if group == 'year':
        df['year'] = df.index.year
    elif group == 'hour':
        df['hour'] = df.index.hour
    elif group == 'day':
        df['day'] = df.index.day
    elif group== 'month':
        df['month'] = df.index.month
    elif group== 'day_of_week':
        df['day_of_week'] = df.index.weekday
    else: 
        print('Invalid group')
        return None
    
    df_grouped = df.groupby(group).mean()
    df_grouped_std = df.groupby(group).std()
    return df_grouped, df_grouped_std

def plot_group_by(df, models, target, path=None, pdf=None, ylabel='AE', group='hour', resids=True, std=False):
    plt.figure(figsize=(20, 10))
    df_mean, df_std = group_by_(df, group, models) 
    i = 0

    for mod in models:
        if mod == target:
            models.remove(target)
            pass
            
        elif mod not in df_mean.columns:
            print(f'{mod} not in columns')
            models.remove(mod)
        else:
            plt.plot(df_mean.index, df_mean[mod], label=mod)
            if std: 
                plt.fill_between(df_mean.index, df_mean[mod]-df_std[mod], df_mean[mod]+df_std[mod], alpha=0.3)
            i+=1
    
    plt.legend()
    plt.ylabel(ylabel)
    xlabel = f'{group.capitalize()}'
    plt.xlabel(xlabel)
    plt.title(f'Mean {ylabel} per {group.capitalize()}')
    fig = plt.gcf()
    plt.close()
    return fig

def group_by_two(df, group1, group2,):
    # Create new columns for grouping
    if group1 == 'year':
        df['year'] = df.index.year
    elif group1 == 'hour':
        df['hour'] = df.index.hour
    elif group1 == 'day':
        df['day'] = df.index.day
    elif group1 == 'month':
        df['month'] = df.index.month
    elif group1 == 'day_of_week':
        df['day_of_week'] = df.index.weekday
    else: 
        print('Invalid group1')
        return None, None
    
    if group2 == 'year':
        df['year'] = df.index.year
    elif group2 == 'hour':
        df['hour'] = df.index.hour
    elif group2 == 'day':
        df['day'] = df.index.day
    elif group2 == 'month':
        df['month'] = df.index.month
    elif group2 == 'day_of_week':
        df['day_of_week'] = df.index.weekday
    else: 
        print('Invalid group2')
        return None, None
    
    # Group by both categories
    df_grouped = df.groupby([group1, group2]).mean()
    df_grouped_std = df.groupby([group1, group2]).std()
    return df_grouped, df_grouped_std

def plot_by_two_groups(df, models, target, path=None, pdf=None, ylabel='AE', group1='day_of_week', group2='hour'):
    mean_group, _ = group_by_two(df, group1, group2)
    # print(mean_group)
    combined = []
    mean_group = mean_group.reset_index()
    for i in range(mean_group.shape[0]):
        combined.append(f"{group1}: {int(mean_group.loc[i][group1])} - {group2}: {int(mean_group.loc[i][group2])}")
        
    mean_group['combined'] = combined
    x_labels = mean_group['combined']
    plt.figure(figsize=(20, 10))
    for mod in models:
        if mod != target:
            plt.plot(x_labels, mean_group[mod], label=mod)

    plt.xticks(rotation=90) 
    plt.xlabel(f'{name_group[group1]} - {name_group[group2]}')
    plt.ylabel(ylabel)
    plt.title(f'Mean {ylabel} per {name_group[group1]} and {name_group[group2]}')
    plt.legend()
    plt.tight_layout()
    fig = plt.gcf()
    plt.close()
    return fig

name_group = {'year': 'Year', 'hour': 'Hour', 'day': 'Day', 'month': 'Month', 'day_of_week': 'Day of Week'}

def filter_data_by_day_month(df, day, month, year=2021):
    df_day_month = df[(df.index.day == day) & (df.index.month == month) & (df.index.year == year)]
    if df_day_month.empty:
        print(f'No data for day {day} and month {month} and year {year}')
    return df_day_month

def plot_specific_date(df, day, month, year, models, target, path=None, pdf=None, xlabel='Time', ylabel='BQ (kWh)', title=None, resids=False):
    plt.figure(figsize=(14, 7))
    df_filtered = filter_data_by_day_month(df, day, month, year)
    for mod in models:
        if mod == target:
            plt.plot(df_filtered.index, df_filtered[mod], label=mod, c='r', linewidth=2)
        elif mod not in df.columns:
            print(f'{mod} not in columns')
        else:
            plt.plot(df_filtered.index, df_filtered[mod], label=mod)
    if resids:
        plt.axhline(y=0, color='r', linestyle='--', linewidth=1)
    
    plt.legend()
    plt.ylabel(ylabel)
    plt.xlabel(xlabel)
    plt.title(f'Day {day} Month {month} Year {year}')
    fig = plt.gcf()
    plt.close()
    return fig

def plot_autocorrelation(df, models, lag_n, target=None, path=None, pdf=None):

    cross_corr = {}
    for m in models:
        curr_lag = pd.concat([df[m]]+ [df[m].shift(n) for n in range(1, lag_n)], axis=1)
        curr_lag.columns = ['t'] + [f't-{n}' for n in range(1, lag_n)]
        print(curr_lag.head())
        curr_corr =  curr_lag.corr()
        print(curr_corr.head())
        cross_corr[m] = curr_corr['t']
    if target is not None:
        df_lag = pd.concat([df[target]] + [df[target].shift(n) for n in range(1, lag_n)], axis=1)
        df_lag.columns = ['t'] + [f't-{n}' for n in range(1, lag_n)]
        lag_corr = df_lag.corr()
        
        cross_corr[target] = lag_corr['t']
    cross_corr_df = cross_corr
    print(cross_corr_df.head())
    plt.figure(figsize=(20, 10))
    plt.plot(cross_corr_df)
    plt.xticks(rotation=90)
    # plt.legend()
    plt.title(f'AutoCorrelation')
    fig = plt.gcf()
    plt.close()
    return fig

def plot_lag_plots(df, target, path=None, pdf=None):
    axes, fig = plt.subplots(2, 3, figsize=(20, 10))
    for i, lag_n in enumerate([12, 24, 48, 96, 168, 192]):
        axes[i//3, i%3] =  pd.plotting.lag_plot(df[target], lag=lag_n).get_figure()
    if pdf:
        pdf.savefig()
    elif path:
        plt.savefig(path+"lag_plots.png")
        plt.show()
    else:
        plt.show()
    # pdf.savefig()
    plt.close()


if __name__ == "__main__":
    csv_file, out_dir = sys.argv[1], sys.argv[2]
    for v in [csv_file, out_dir]:
        if not v or v == "":
            raise ValueError("Please provide all the required arguments")
    target = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3]!='' else 'BQ'
    ratio = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4]!='' else 1
        
    if csv_file.split('.')[-1] != 'csv' and os.path.isdir(csv_file):
        print(f"Reading data from folder {csv_file}")
        df = read_results(csv_file)
    elif csv_file.split('.')[-1] == 'csv':
        print(f"Reading data from csv {csv_file}")
        df = read_raw_data_csv(csv_file)
    else:
        raise ValueError(f"Invalid file type {csv_file}")
    
    print(df.head())
    print("Nan values in dataset: ", df.isna().sum().sum())
    df.dropna(inplace=True, axis=0) 

    df_dict = split_train_test(df, float(ratio))
    df_train = df_dict['train']

    X_train, y_train = df_train.drop(target, axis=1), df_train[target]

    models = df.columns.tolist()
    if target not in models:
        raise ValueError(f"Target variable {target} not found in dataset")
    models.remove(target)

    # Calculations
    corr_ = pd.DataFrame(np.corrcoef(df_train.values, rowvar=False), columns=df_train.columns, index=df_train.columns)
    # corr_ = df_train.corr()
    error = X_train.sub(y_train, axis=0)
    corr_error = pd.DataFrame(np.corrcoef(error.values, rowvar=False), columns=error.columns, index=error.columns)
    se =  pd.DataFrame(df_train)
    se = se.sub(df[target], axis=0)
    se.drop(columns=[target], inplace=True)
    se = se.apply(lambda x: x**2)
    print(se.head())

    # Store data summary
    name = csv_file.split('.')[0].split('/')[-1]
    out_dir = f"{out_dir}/{name}"
    os.makedirs(out_dir, exist_ok=True)

    
    # Summarize metrics
    print("Applying metrics")
    _, errors, errors_summary = apply_and_summarize_metrics(X_train, y_train, models, 0)

    display_summary(errors_summary, outpath=out_dir)
    print("Metrics stored in ", out_dir, " as errors_summary.html and errors_summary.csv")

    # Create a PDF to store all plots
    pdf_path = f"{out_dir}/all_plots.pdf"
    plots = [
        generate_pairplot_error(error),
        # generate_pairplot(df_train, target=target),
        # plot_correlation_matrix(corr_),
        # plot_correlation_matrix(corr_error, title='Correlation Matrix Error'),
        # plot_group_by(se, models, target, ylabel='SE', group='hour'),
        # plot_group_by(se, models, target, ylabel='SE', group='month'),
        # plot_group_by(se, models, target, ylabel='SE', group='day_of_week'),
        # plot_by_two_groups(se, models, target, ylabel='SE', group1='day_of_week', group2='hour'),
        # plot_by_two_groups(se, models, target, ylabel='SE', group1='month', group2='year'),
        plot_autocorrelation(se,  models,48),
        plot_autocorrelation(se,  models,200),
        plot_autocorrelation(se,  models,1000)
    ]

    # pp = generate_pairplot(df_train, target=target)
    # corr_plot = plot_correlation_matrix(corr_)
    # corr_plote = plot_correlation_matrix(corr_error, title='Correlation Matrix Error')
    
    # print("Plotting Group by")
    # st = time.process_time()
    # pgbh = plot_group_by(se, models, target, ylabel='SE', group='hour')
    # pgbm = plot_group_by(se, models, target, ylabel='SE', group='month')
    # pgbdow =  plot_group_by(se, models, target, ylabel='SE', group='day_of_week')
    # print("Group by plot time", time.process_time()-st)

    # print("Plotting Group by Constraints")
    # pgbdh = plot_by_two_groups(se, models, target, ylabel='SE', group1='day_of_week', group2='hour')
    # pgbym = plot_by_two_groups(se, models, target, ylabel='SE', group1='year', group2='month')

    
    # print("Plotting Lag plots")
    # st = time.process_time()
    # pa = plot_autocorrelation(se,  models,48)
    # pa200 = plot_autocorrelation(se,  models,200)
    # pa1000 = plot_autocorrelation(se,  models,1000)
    # print("Autocorrelation plot time", time.process_time()-st)

    with PdfPages(pdf_path) as pdf:
        for plot in plots:
            pdf.savefig(plot)
        # print("Generating Pairplots")
        # # generate_pairplot(df_train, pdf=pdf, target=target)
        # st = time.process_time()
        # pdf.savefig(ppe)
        # it = time.process_time()
        # print(f"Time taken to save pairplot error: {it-st}")
        # pdf.savefig(pp)
        # et = time.process_time()
        # print(f"Time taken to save pairplot: {et-it}")
        # print("Generating Pairplot Error")

        # print("Plotting Correlation Matrix")
        # st = time.process_time()
        # pdf.savefig(corr_plot)
        # pdf.savefig(corr_plote)     
        # print("Corrleation plot time", time.process_time()-st)

        # st = time.process_time()
        # pdf.savefig(pgbh)
        # pdf.savefig(pgbm)
        # pdf.savefig(pgbdow)
        # print("Group by plot time", time.process_time()-st)


        # print("Plotting Group by Constraints")
        # st = time.process_time()
        # pdf.savefig(pgbdh)
        # pdf.savefig(pgbym)
        # print("Group by plot time", time.process_time()-st)

        
        # # plot autocorrelation
        # # plot_autocorrelation(df_train, models, target=target, pdf= pdf)

    print("All plots stored in ", pdf_path)

