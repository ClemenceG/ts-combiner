import pandas as pd
import os

class Dataset():
    def __init__(self, fp = None,
                 fn = '112023_012024_gross_model_data.csv',
                 drop_col = 'Unnamed: 6',
                model_cols = ['ch', 'p', 'y']) -> None:
        

        if not(fp is None):
            fn = os.path.join(fp, fn)
        self.fn = fn
        self.df = None
        self.gross_df = None
        self.drop_col = drop_col
        self.model_cols = ['ch', 'p', 'y']
    
    def get_data(self, verbose=False) -> None:
        log_messages = f'Loading file: {self.fn}\n'
        df = pd.read_csv(self.fn)
        
        self.gross_df = df
        df[self.model_cols] = df[self.model_cols].astype('float64')

        df.drop(self.drop_col, axis=1, inplace=True)

        df.timestamp = pd.to_datetime(df.timestamp, format='%Y%m%d%H%M')
        df['date'] = pd.to_datetime(df['date'], format='%Y%m%d%H%M')  # Fixed to properly assign the transformed column

        log_messages += '------------------------\n'
        log_messages += f'Initial Count: {df.shape[0]}\n'
        start = df['date'].iloc[0]
        end = df['date'].iloc[-1]
        log_messages += f'Start date: \t{start}\n'
        log_messages += f'End date: \t{end}\n'
        log_messages += f'Day Count: \t{end - start}\n'

        log_messages += '------------------------\n'
        log_messages += f'Null Values Dropped: \n{df.isnull().sum()}\n'
        df.dropna(inplace=True)
        log_messages += '-------------------------\n'
        log_messages += f'Final Count: {df.shape[0]}\n'
        self.start_dt = df['date'].iloc[0]
        self.end_dt = df['date'].iloc[-1]
        log_messages += f'Final Start date: \t{self.start_dt}\n'
        log_messages += f'Final End date: \t{self.end_dt}\n'
        log_messages += f'Final Day Count: \t{self.end_dt - self.start_dt}\n'

        log_messages += '-------------------------\n'
        df.set_index('date', inplace=True)
        log_messages += 'Final Header:\n'
        log_messages += f'{df.head()}\n'

        log_messages += 'DataTypes: \n'
        log_messages += f'{df.dtypes}\n'

        self.df = df

        if verbose:
            print(log_messages)

        return df

    def add_date_info(self):
        self.df['month'] = self.df.timestamp.dt.month
        self.df['weekday'] = self.df.timestamp.dt.weekday
        self.df['day'] = self.df.timestamp.dt.day
        self.df['hour'] = self.df.timestamp.dt.hour
        print(self.df.head())
    
    # def split_target(self, target='BQ'):
    #     if self.df is None: self.get_data()
    #     self.X = self.df.drop(target, axis=1)
    #     if 'timestamp' in self.X.columns: self.X = self.X.drop('timestamp', axis=1)
    #     self.y = self.df[target]
    #     # print(y)
    #     return self.X, self.y