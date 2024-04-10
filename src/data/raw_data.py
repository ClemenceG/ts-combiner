import pandas as pd
import sys
import os
from datetime import datetime

from utils import split_train_test, read_raw_data_csv

if __name__ == '__main__':

    if len(sys.argv) == 3:
        data_file = sys.argv[1]
       
        train_ratio = sys.argv[2]

        if train_ratio == '':
            print(f'Train/Test ratio not provided, only cleaning')
            train_ratio = None
        else:
            # assert float(train_ratio)
            train_ratio = float(train_ratio)
            assert train_ratio <= 1 and train_ratio >= 0, "Train Ratio must be between 0,1"
            print(f'Splitting {data_file} into train/test data with train ratio {train_ratio}') 
            
    else:
        print("Specify accessible data file")
        print(f'{sys.argv[1]} not found')
    

    df = read_raw_data_csv(data_file, drop_cols = ['Unnamed: 6'])
    if data_file[-4:] == '.csv':
        out_fp = data_file[:-4]


    if train_ratio:
        # print(os.path.dirname(data_file))
        data_dict = split_train_test(df, train_ratio=train_ratio, store=True, fp=out_fp)
    else: 
        print(f'Storing clean data...')
        # os.makedirs(out_fp, exist_ok=True)
        train_fn = out_fp+'_clean.csv'
        
        df.to_csv(train_fn)
        print(f'Clean data saved to : {train_fn}')