from src_python.metrics import (
    summarize_metrics, apply_metrics_to_df, convert_metric_names, 
    calculate_abs_error, calculate_overperformance, calculate_sqr_error, calculate_abs_percent_error, 
    calculate_above_threshold, calculate_underperformance, calculate_times_underperformed, calculate_error,
    apply_and_summarize_metrics, summarize_metrics, apply_metrics_to_df
)
# from models.utils import convert_model_names

from src_python.prediction_parsing import (
    for_multiple_experiments, for_one_experiment, get_BQ_attributes, get_one_folder_BQ_attributes
)


from src_python.visualizations import (
    display_summary, vplot_metric,
    plot_last_day,
    plot_one_experiment_coefs, plot_coefs_vs_time_each, plot_coefs_vs_time_combined,
    plot_average_over_step, plot_violin_ranking, plot_mae, ranking_violin_plot, select_plot_data
)

from src_python.coef_analysis_utils import format_coefs, load_coefs_one_exp, average_coefs

import argparse
import pandas as pd
import os
def check_folder(folder):
    if not os.path.exists(folder):
        os.makedirs(folder)
    return folder


def analyse_multiple_exp(input_folder, curr_type, out_dir='analysis', target='BQ'):
    # Get names
    target, folder_names, base, _, base_models, best_base, test_file = get_BQ_attributes(
        input_dir=input_folder, testing=curr_type, out_dir=out_dir, test_file_idx = 1)

    if out_dir == 'analysis':
        out_dir = os.path.join(input_folder, 'analysis')
    check_folder(out_dir)

    # For Insample Results, Oosample Res
    print()
    for res in ['in-sample predictions', 'out-of-sample predictions', 'last insample']:

        curr_out_dir = os.path.join(out_dir, res)
        # if not(os.path.isdir(curr_out_dir)): continue

        print('Parsing Results for ', res, '...')
        print('Exporting to :', curr_out_dir, '')
        # 1. Parse results for all experiments
        results_combined = for_multiple_experiments(folder_names, input_folder,res)
        check_folder(curr_out_dir)

        test_results = results_combined[test_file]
        assert test_results.isna().sum().sum() ==0
        # test_results.dropna(inplace=True, axis=0, how='any')
        ENS_MODELS = [model for model in test_results.columns if model not in base_models]
        ENS_MODELS.remove(target)

        # print('Base Models : ', base_models)
        # print('Ensemble Models : ', ENS_MODELS)

        # 2. Calculate Errors
        res_summary = {}
        prediction_metrics = {}
        for k, res in results_combined.items():
            print(f'Parsing {k}')
            # print(res.head())
            prediction_metrics[k] = apply_metrics_to_df(res, res['BQ'], base_models +ENS_MODELS)
            assert prediction_metrics[k].isna().sum().sum() == 0
            res_summary[k] = summarize_metrics(prediction_metrics[k], base_models + ENS_MODELS)
            assert res_summary[k].isna().sum().sum() ==0
        print('Calculating Errors and Storing 4 best models for each Experiment...')

        n = 4
        temp_best = {k: res.loc[list(res['abs_error_mean'].nsmallest(n).index),:] for k, res in res_summary.items()}
        best_res = {}
        for k, v in temp_best.items():
            for idx in v.index:
                best_res[''+k+'_'+idx] =  v.loc[idx, :]
        print('Exporting to:', out_dir)

        # 3. Store HTML Errors for n best
        display_summary(pd.DataFrame(best_res).T, ["quantile"], classifying='abs_error_mean', outpath=curr_out_dir)
        
        # 4. Plots:
        print('Plotting Errors...')
        mse_summary, std_summary, mae_summary, title = select_plot_data(res_summary, testing=curr_type, ENS_MODELS=ENS_MODELS, best_base=best_base)

        # i. Plot MSE vs Hyperparam
        plot_mae(mae_summary, std_summary, title, curr_type, curr_out_dir)
        # ii.  Ranking violon plot
        ranking_violin_plot(mse_summary, curr_type, curr_out_dir)
        print('-'*50)
    return



def avg_over_step(results, base_models, ENS_MODELS, step=24):
    abs_errors = apply_metrics_to_df(results, results, base_models+ENS_MODELS, metrics={'abs_error': calculate_abs_error})
    abs_errors.drop(['BQ']+ENS_MODELS+base_models+[f'M{n}_abs_error' for n in range(2, 21) if n !=4], axis=1, inplace=True, errors='ignore')
    abs_errors['step_div'] = [idx % step for idx in range(abs_errors.shape[0])]
    abs_errors = abs_errors.groupby('step_div').mean()
    # print(abs_errors.columns, abs_errors.index)
    return abs_errors

def analyse_one_exp(input_folder, out_dir='analysis', target= 'BQ', verbose=False): 

    if out_dir == 'analysis':
        out_dir = os.path.join(input_folder, 'analysis')
    check_folder(out_dir)
    # Set names names
    target, base, outpath, base_models, best_base, _, step = get_one_folder_BQ_attributes(
        input_dir=input_folder, target=target, out_dir=out_dir)
    
    print()
    # For Insample Results, Oosample Res
    for res in ['in-sample predictions', 'out-of-sample predictions', 'last insample']:
        # print('Parsing Results for ', res, '...')
        curr_out_dir = os.path.join(out_dir, res)
        check_folder(curr_out_dir)
        print('Exporting to :', curr_out_dir)
        # 1. Parse results
        print('Parsing Results for ', res, '...')
        results_combined = for_one_experiment(os.path.join(input_folder, res), verbose=verbose)
        test_results = results_combined
        assert test_results.isna().sum().sum() ==0
        # test_results.dropna(axis=0, how='any', inplace=True)
        print(test_results.head)

        ENS_MODELS = [model for model in test_results.columns if model not in base_models]
        ENS_MODELS.remove(target)
        
        # 2. Calculate Errors
        print('Calculating Errors and storing as HTML...')
        # 3. Store HTML Errors for n best
        errors = apply_metrics_to_df(test_results, test_results[target], base_models+ENS_MODELS)
        metrics, errors, errors_summary = apply_and_summarize_metrics(test_results, test_results[target], base_models +ENS_MODELS, step=0)
        # display_summary(errors_summary, outpath=out_path+'metrics.html')

        # errors_summary.to_csv(os.path.join(out_dir, 'metrics.csv'))
        display_summary(errors_summary, outpath=curr_out_dir)
        # 4. Plots:
            # i. Plot MSE vs Hyperparam
            # step = 24
        # print(errors.iloc[-1000:, :].shape, step)
        print('Plotting Average Error over Training Step...')
        plot_last_day(test_results, target, base_models, out_dir=curr_out_dir)
         
        step  = 24 if step == 0 else step
        # plot_average_over_step(errors.iloc[-365:, :], target, base_models+ENS_MODELS, step, out_dir=curr_out_dir)
            # ii.  Ranking violon plot
        print('Plotting Violin Ranking...')
        _, mae_list, _ = metrics_over_step(errors.iloc[-123:, :], base_models+ENS_MODELS, step, out_dir=curr_out_dir)
        plot_violin_ranking(mae_list, out_dir=curr_out_dir)
        print('-'*50)


    # Process Coefs:
    coef_dict = load_coefs_one_exp(os.path.join(input_folder, 'coefs'), base_models)
    # print(coef_dict['0_' + ENS_MODELS[0]+'.csv'])
    coef_out_dir = os.path.join(out_dir, 'coefs')
    check_folder(coef_out_dir)

    print('Plotting Coefs...')
    if coef_dict['0_' + ENS_MODELS[0]+'.csv'].shape[0] <= 2:
        process_static_coefs(coef_dict, base_models, ENS_MODELS, out_dir=coef_out_dir)
    else:
        process_dynamic_coefs(coef_dict, step, base_models, out_dir=coef_out_dir)

    pass

def process_static_coefs(coef_dict, base_models, ens_models, out_dir):
# ['0_' + ens_models[0] + '.csv']
    coefs, dates = format_coefs(coef_dict, split_day=True)
    static_concat = coefs[coefs.date == dates[0]]
    # print(static_concat.)
    static_concat.drop('date', axis=1, inplace=True)
    plot_one_experiment_coefs(static_concat, path=out_dir)
    plot_one_experiment_coefs(static_concat, path=out_dir, intercept=True)
    
    # plot_coefs_vs_time_combined(coefs, '3_months', base_models, -60, -1,outpath=out_dir)
    pass


def process_dynamic_coefs(coef_dict, step, base_models, out_dir):
    
    coef_avg = average_coefs(coef_dict, step)
    coefs, dates = format_coefs(coef_dict, split_day=True)

    plot_coefs_vs_time_combined(coefs, 'ten_model_2_yrs', base_models, 0, 730,outpath=out_dir)

    pass



def metrics_over_step(errors, models, step, out_dir=None):
    errors_summary_step = summarize_metrics(errors, models, metrics =['error', 'abs_error','above_700', 'above_900'], step = step)

    mae_list = [summary['abs_error_mean'][models] for summary in errors_summary_step]
    # mae_list = [summary['abs_error_mean'][ENS_MODELS+['ch', 'p']] for summary in errors_summary_step]

    mae_list = pd.concat(mae_list, axis=1)
    mae_list_order = mae_list.mean(axis=1).sort_values()   
    mae_list = mae_list.reindex(mae_list_order.index)

    mae_list.columns = [errors.index[idx] for idx in range(1, errors.shape[0], step)]
    styled = mae_list.style.background_gradient(axis=0, cmap='Blues')
    styled
    if out_dir:
        f=open(os.path.join(out_dir,'errors_summary_step.html'),"w") 
        f.write(styled.to_html())
        mae_list.to_csv(os.path.join(out_dir, 'errors_summary.csv'))
        f.close()
    return errors_summary_step, mae_list, styled


if __name__ =="__main__":
# Get Folder
# Tag for One experiment or Multiple experiments
    parser = argparse.ArgumentParser(prog='Combined Predictions Analysis', description='Analyse import analysis')
    parser.add_argument('in_folder', type=str, help='folder containing one or more experiments from the tool')

    parser.add_argument('-m', '--multiple', action='store_true') # Stores true if used
    parser.add_argument('-o', '--output', type=str, default='analysis', help='optional output path, default is input folder')
    parser.add_argument('-p', '--param', type=str, help='if multiple exp: type of hyperparameter: None, train_window, step, adap, split_day, nb_models')
    parser.add_argument('-v', '--verbose', action='store_true')
    parser.add_argument('-t', '--target', type=str, help='target variable', default='BQ')
    args = parser.parse_args()
    
    if args.multiple and args.param is None:
        parser.error("--multiple requires --hyperp among:  None, train_window, step, adap, split_day, nb_models")

    print(args)


    if args.multiple:
        analyse_multiple_exp(args.in_folder, args.param, args.output, target=args.target)
    else:
        analyse_one_exp(args.in_folder, args.output, target=args.target)
