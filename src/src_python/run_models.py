from multiple_experiments import Combined_Experiment
from experiment import Experiment
from data.utils import read_raw_data_csv, split_train_test, split_target

import sys


if __name__ == '__main__':
    # python3 run_models flag config_file data_path train_ratio
    
    if len(sys.argv) == 5:
        data_file = sys.argv[3]
       
        train_ratio = sys.argv[4]
        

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
        print('Split...')
        data_dict = split_train_test(df, train_ratio=train_ratio, store=True, fp=out_fp)

    else: 
        print(f'Storing clean data...')
        # os.makedirs(out_fp, exist_ok=True)
        train_fn = out_fp+'_clean.csv'
        
        df.to_csv(train_fn)
        print(f'Clean data saved to : {train_fn}')

        data_dict = {'train':df, 'test':None}

    for k, v in data_dict.items():
        if v is None: continue
        X, y = split_target(v)
        data_dict[k] = {'X': X, 'y':y}


    # print(os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) >= 3:
        config_file = sys.argv[2]
        print("Training Model using config file :", config_file)
    else:
        print("Specify Config file")

    if int(sys.argv[1]) == 0:
        experiment = Experiment()
        experiment.read_config(config_file)
        # experiment.get_data()
        # data_dict = tuning_pipeline.split_train_test(df)
        experiment.train(data_dict)
        experiment.evaluate()
    else:
        print('Training multiple models...')
        comb_exp = Combined_Experiment()
        comb_exp.read_config(config_file)
        comb_exp.init_experiments(data_dict)
        # comb_exp.get_data()
        # data_dict = tuning_pipeline.split_train_test(df)
        comb_exp.train_all()
        comb_exp.evaluate_all()
        # ARG1: config 