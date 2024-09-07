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

def plot_correlation_matrix(corr_matrix, pdf, title=None):
    mask = np.tril(np.ones_like(corr_matrix, dtype=bool))
    np.fill_diagonal(mask, False)
    plt.figure(figsize=(16, 20))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='Reds', fmt='.3f', 
                linewidths=0.5, vmin=0, vmax=1)
    if title: 
        plt.title('Correlation Matrix')
    pdf.savefig()
    plt.close()


def generate_pairplot(df, pdf, target='BQ'):
    sns.pairplot(df, hue=target, palette='coolwarm')
    plt.title(f'Pairplot of Data with {target} as hue')
    pdf.savefig()
    plt.close()

def generate_pairplot_error(df, pdf):
    sns.pairplot(df)
    plt.title('Pairplot of Errors')
    pdf.savefig()
    plt.close()

def group_by_hour(df, group, models):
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

def plot_group_by(df, models, target, pdf, ylabel='AE', group='hour', resids=True, std=False):
    plt.figure(figsize=(20, 10))
    df_mean, df_std = group_by_hour(df, group, models) 
    for mod in models:
        if mod == target:
            pass
        elif mod not in df_mean.columns:
            print(f'{mod} not in columns')
        else:
            plt.plot(df_mean.index, df_mean[mod], label=mod)
            if std: 
                plt.fill_between(df_mean.index, df_mean[mod]-df_std[mod], df_mean[mod]+df_std[mod], alpha=0.3)
    
    plt.legend()
    plt.ylabel(ylabel)
    xlabel = f'{group.capitalize()}'
    plt.xlabel(xlabel)
    plt.title(f'Mean {ylabel} per {group.capitalize()}')
    pdf.savefig()
    plt.close()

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

def plot_by_two_groups(df, models, target, pdf, ylabel='AE', group1='hour', group2='day_of_week'):
    mean_group, _ = group_by_two(se, group1, group2)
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
    plt.xlabel(f'{group1} - {group2}')
    plt.ylabel(ylabel)
    plt.title(f'Mean {ylabel} per {group1} and {group2}')
    plt.legend()
    plt.tight_layout()
    pdf.savefig()
    plt.close()

def filter_data_by_day_month(df, day, month, year=2021):
    df_day_month = df[(df.index.day == day) & (df.index.month == month) & (df.index.year == year)]
    if df_day_month.empty:
        print(f'No data for day {day} and month {month} and year {year}')
    return df_day_month

def plot_specific_date(df, day, month, year, models, target, pdf, xlabel='Time', ylabel='BQ (kWh)', title=None, resids=False):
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
    pdf.savefig()
    plt.close()


def plot_autocorrelation(df, target, models, pdf):
    for lag_n in [48, 200, 1000]:
        cross_corr = {}
        for m in models:
            curr_lag = pd.concat([df.BQ] + [df[m].shift(n) for n in range(1, lag_n)], axis=1)
            curr_lag.columns = ['t'] + [f't-{n}' for n in range(1, lag_n)]
            curr_corr = curr_lag.corr()
            cross_corr[m] = curr_corr['t']

        df_lag = pd.concat([df[target]] + [df.BQ.shift(n) for n in range(1, lag_n)], axis=1)
        df_lag.columns = ['t'] + [f't-{n}' for n in range(1, lag_n)]
        lag_corr =df_lag.corr()
        cross_corr[target] = lag_corr['t']
        cross_corr_df = pd.DataFrame(cross_corr)
        plt.figure(figsize=(20, 10))
        plt.plot(cross_corr_df)
        plt.xticks(rotation=90)
        # plt.legend()
        plt.title(f'AutoCorrelation')
        pdf.savefig()
        plt.close()

def plot_lag_plots(df, target, pdf):
    axes, fig = plt.subplots(2, 3, figsize=(20, 10))
    for i, lag_n in enumerate([12, 24, 48, 96, 168, 192]):
        axes[i//3, i%3] =  pd.plotting.lag_plot(df[target], lag=lag_n).get_figure()
    pdf.savefig()
    plt.close()


if __name__ == "__main__":
    csv_file, out_dir, target, ratio = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    for v in [csv_file, out_dir, target, ratio]:
        if not v or v == "":
            raise ValueError("Please provide all the required arguments")
    print(os.path.exists(csv_file))
    if csv_file.split('.')[-1] != 'csv' and os.path.isdir(csv_file):
        print(f"Reading data from folder {csv_file}")

        df = read_results(csv_file)
    elif csv_file.split('.')[-1] != 'csv':
        print(f"Reading data from csv {csv_file}")
        df = read_raw_data_csv(csv_file)

    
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
    corr_ = df_train.corr()
    error = X_train.sub(y_train, axis=0)
    se =  pd.DataFrame(df_train)
    se = se.sub(df[target], axis=0)
    se.drop(columns=[target], inplace=True)
    se = se.apply(lambda x: x**2)
    print(se.head())

    # Store data summary
    name = csv_file.split('.')[0].split('/')[-1]
    out_dir = f"{out_dir}/{name}"
    os.makedirs(out_dir, exist_ok=True)

    # Create a PDF to store all plots
    pdf_path = f"{out_dir}/all_plots.pdf"
    with PdfPages(pdf_path) as pdf:

        generate_pairplot(df_train, pdf, target=target)
        generate_pairplot_error(error, pdf)
        plot_correlation_matrix(corr_, pdf)
        plot_group_by(se, models, target, pdf, ylabel='SE', group='hour')
        plot_group_by(se, models, target, pdf, ylabel='SE', group='month')
        # plot_group_by(se, models, target, pdf, ylabel='SE', group='day_of_week')
        # plot_by_two_groups(se, models, target, pdf, ylabel='SE', group1='day_of_week', group2='hour')
        # plot_by_two_groups(se, models, target, pdf, ylabel='SE', group1='year', group2='month')

        # plot autocorrelation
        # plot_autocorrelation(df_train, target, models, pdf)
        # plot_autocorrelation(se, target, models, pdf)


    # Summarize metrics
    _, errors, errors_summary = apply_and_summarize_metrics(X_train, y_train, models, 0)

    display_summary(errors_summary, outpath=os.path.join(out_dir, 'errors_sum.html'))
