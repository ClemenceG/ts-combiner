import pandas as pd
import os
from sklearn.model_selection import TimeSeriesSplit

def summarize_df(df):
    summary = pd.DataFrame(df.describe())
    pres_summary = (
        summary.style.background_gradient()
        .set_table_attributes("style = 'display: inline'")
        .set_caption("Statistics of the Dataset")
        .set_table_styles([{"selector": "caption", "props": [("font-size", "16px")]}])
    )
    display(pres_summary)
    return summary

def split_target(df, target='BQ'):
    assert df is not None, "DataFrame is None."
    assert target in df.columns, f"'{target}' column is not present in the DataFrame."

    X = df.drop(columns=[target])  # Features DataFrame
    
    if 'timestamp' in X.columns: X = X.drop('timestamp', axis=1)

    y = df[target]  # Target Series
    
    assert X.shape[0] == y.shape[0], f'Shape mismatch: X:{X.shape[1]}, y:{y.shape[0]}'
    
    return X, y

def split_train_test(df: pd.DataFrame, train_size: int, store=True, fp='') -> dict:
    N, _ = df.shape
    train_days = N * df['train_size'] // 24
    train_size = int(train_days * 24)

    train, test = df.iloc[:train_size], df.iloc[train_size:]

    log = f'Train size: \t{train.shape} \nTest size: \t{test.shape}'
    print(log)

    if store:
        train_fn = os.join.path(fp, 'train_data.csv')
        test_fn = os.join.path(fp, 'test_data.csv')

        train.to_csv(train_fn)
        test.to_csv(test_fn)
        print(f'Train data saved to {train_fn}\nTest data saved to {test_fn}')

    return {"train": train, "test": test}

def time_series_cv_splits(cv=5, valid_days=7):
    test_samples = valid_days * 24
    tscv = TimeSeriesSplit(n_splits=cv, test_size=test_samples)
    return tscv