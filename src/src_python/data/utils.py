import pandas as pd
import os
from typing import List
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit


def read_raw_data_csv(fn, drop_cols:List[str]=[], verbose=True) -> pd.DataFrame:
    """
    Returns: one dataframe target and input columns
    """
    log_messages = f'Loading file: {fn}\n'
    df = pd.read_csv(fn)
    
    temp_date = df.iloc[0]['date']


    try:
        datetime.strptime(str(int(temp_date)), "%Y%m%d%H%M")
        df['date'] = pd.to_datetime(df['date'], format='%Y%m%d%H%M')
    except ValueError as e:
        try:
            df['date'] = df['date'].str.split('.', expand=True)[0]
            df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%dT%H:%M:%S')    
        except ValueError as e:
            try:
                datetime.strptime(str(temp_date), "%Y-%m-%d %H:%M:%S")
                df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d %H:%M:%S')
            except ValueError as e:
                print('Invalid datetime format: must be %Y%m%d%H%M, %Y-%m-%d %H:%M or %Y-%m-%d %H:%M:%S')
                exit()

    df = _drop_cols(df, drop_cols)

    log_messages += '------------------------\n'
    log_messages += f'Initial Count: {df.shape[0]}\n'
    print(df.head())
    start = df.iloc[0]['date']
    end = df['date'].iloc[-1]
    log_messages += f'Start date: \t{start}\n'
    log_messages += f'End date: \t{end}\n'
    log_messages += f'Day Count: \t{end - start}\n'

    df.dropna(inplace=True)

    log_messages += '-------------------------\n'
    start = df['date'].iloc[0]
    end = df['date'].iloc[-1]
    log_messages += f'Final start date: \t{start}\n'
    log_messages += f'Final end date: \t{end}\n'
    log_messages += f'Final day Count: \t{end - start}\n'
    df.set_index('date', inplace=True)
    log_messages += 'Final Header:\n'
    log_messages += f'{df.head()}\n'

    

    # log_messages += 'DataTypes: \n'
    # log_messages += f'{df.dtypes}\n'

    # self.df = df

    if verbose:
        print(log_messages)
    return df

def _drop_cols(df, drop_cols):
    drop_cols.append('timestamp')
    drop_cols.append('Unnamed: 0')
    drop_cols.append('Unnamed: 6')
    for col in drop_cols:
        if col in df.columns:
            print(f'Dropping {col}')
            df.drop(col, axis=1, inplace=True) 
        else:
            print(f'{col} not found in column names')
    print(f'Columns: {df.columns}')
    return df
import yaml


def read_config(config_file:str) -> dict:
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    return config


def split_target(df, target='BQ'):
    assert df is not None, "DataFrame is None."
    assert target in df.columns, f"'{target}' column is not present in the DataFrame."

    X = df.drop(columns=[target])  # Features DataFrame
    
    if 'timestamp' in X.columns: X = X.drop('timestamp', axis=1)
    if 'date' in X.columns: X = X.drop('date', axis=1)
    
    y = df[target]  # Target Series
    
    assert X.shape[0] == y.shape[0], f'Shape mismatch: X:{X.shape[1]}, y:{y.shape[0]}'
    
    return X, y

def split_train_test(df: pd.DataFrame, train_ratio, store=False, fp='') -> dict:
    """
    Returns: data_dict = {'train: train_df, test: test_df}
    """
    N, _ = df.shape
    train_days = N * train_ratio // 24
    train_size = int(train_days * 24)

    train, test = df.iloc[:train_size], df.iloc[train_size:]

    log = f'Train size: \t{train.shape} \nTest size: \t{test.shape}\n'

    if store:
        os.makedirs(fp, exist_ok=True)
        train_fn = os.path.join(fp, 'train_data.csv')
        test_fn = os.path.join(fp, 'test_data.csv')

        train.to_csv(train_fn)
        test.to_csv(test_fn)
        log+=f'Train data saved to {train_fn}\nTest data saved to {test_fn}\n'

    log += f'-------------------------\n'
    log += f'-------------------------\n'
    log += f'-------------------------\n'
    print(log)

    return {"train": train, "test": test}

def time_series_cv_splits(cv=5, valid_days=7):
    test_samples = valid_days * 24
    tscv = TimeSeriesSplit(n_splits=cv, test_size=test_samples)
    return tscv

def add_lag(X, y, n):

    # Make a copy of the datasets to avoid modifying the original ones
    X_lag = X.copy()
    y = y.copy()
    # Add col for publication date
    # Find last 2 pm
    # print(X.head())

    indices_at_2pm = X_lag.between_time('14:00', '14:00').index

    # Iterate through each 2 PM index and add the labels from the previous day as new features
    for i in range(len(indices_at_2pm)):
        idx = indices_at_2pm[i]
        # Define the start and end of the previous day
        start_prev_day = (idx - pd.Timedelta(days=1)).replace(hour=0, minute=0, second=0)
        end_prev_day = (idx - pd.Timedelta(days=1)).replace(hour=23, minute=59, second=59)

        if i == len(indices_at_2pm)-1:
            next_idx = X_lag.index[-1]
        else:
            next_idx = indices_at_2pm[i+1]

        # Extract labels from the previous day
        prev_day_labels = y.loc[start_prev_day:end_prev_day]
        # for i in range(24):
        # Ensure there are 24 labels (one for each hour)
        if len(prev_day_labels) == 24:
            # Add each label as a new feature column for the row at the current 2 PM index
            for hour, label in enumerate(prev_day_labels.values.flatten(), 1):
                X_lag.loc[idx:next_idx, f'prev_day_label_{hour}'] = label
            # print(X_lag.dropna().head())
        else:
            print(f"Missing data for the full day before {indices_at_2pm[i]}")


    # Consider last day
    idx = indices_at_2pm[-1]
    # Define the start and end of the previous day
    start_prev_day = (idx - pd.Timedelta(days=1)).replace(hour=0, minute=0, second=0)
    

    # print( X_lag.dropna().shape)
    # print(y.loc[X_lag.dropna().index].shape)
    return X_lag.dropna(), y.loc[X_lag.dropna().index]
    # indices = X_lag.at_time("15:00").index
    # # X['prev_publication'] =  <= 
    
    # print(type(indices[-1]))
    # print(f'index',X_lag.index.date == indices[-1].date())
    # print(y[X_lag.index.date == indices[-1].date()])
    # # False if later than 2pm before
    # print(X_lag.index.date.nunique())
    # # find midnight before

    # # Ensure the datasets are sorted by time
    # X.sort_index(inplace=True)
    # y.sort_index(inplace=True)

    # # Add previous hour labels as features
    # target_name = self.dataset['target_column']
    # while:
        
    #     X[f'{target_name}_lag_{i}'] = y.shift(i)

    # # Update the training dataset
    # return X.dropna(), y.loc[X.dropna().index]