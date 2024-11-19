import sys
# from src.src_python.res_utils import apply_and_summarize_metrics, summarize_df, summarize_metrics, apply_metrics_to_df, display_summary, convert_metric_names, read_results, read_coefs, get_nb_splits, convert_model_names
from .visualizations import display_summary
from .metrics import apply_and_summarize_metrics, apply_metrics_to_df, summarize_metrics
from .prediction_parsing import for_multiple_experiments, get_nb_splits
import os
import pandas as pd

base_models = {
    '20m': ['M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M9', 'M10', 'M11', 'M12', 'M13', 'M14', 'M15', 'M16', 'M17', 'M18', 'M19', 'M20'],
    '3m': ['ch', 'p', 'y']
}

def get_base_models(fn):
    name = fn.split('/')[-1].split('_')[0]

    if name in base_models.keys():
        return base_models[name]
    else:
        exit("No base models for this dataset")
    
def err_per_step(df, models, step, out_dir):
    errors_summary_24 = summarize_metrics(df, models, step = step)
    mse_list = [summary['abs_error_mean'] for summary in errors_summary_24]
    mse_list = pd.concat(mse_list, axis=1)
    mse_all = mse_list.mean(axis=1).sort_values()   
    mse_list = mse_list.reindex(mse_all.index)
    mse_list.columns = [df.index[idx] for idx in range(1, df.shape[0], 24)]
    styled = mse_list.style.background_gradient(cmap='viridis', axis=0)
    styled.to_html(f"{out_dir}/errors_summary_24.html")
    return errors_summary_24, mse_list

if __name__  == "__main__":
    in_path, target = sys.argv[1], sys.argv[2]
    
    print(in_path)
    
    res_path = os.path.join(in_path, 'results')
    coef_path = os.path.join(in_path, 'coefs')
    error_path = os.path.join(in_path, 'errors')
    nb_splits = get_nb_splits(res_path)
    print(res_path.split('/')[-1].split('_')[0])

    res = for_multiple_experiments(res_path)
    print(res.head())
    print("Nan values in dataset: ", res.isna().sum())
    print("Nan Values in dataset: ", res.isna().sum(axis=1))
    
    base_models = get_base_models(res_path)
    base_models = [m for m in base_models if m in res.columns]
    ens_models = [m for m in res.columns if m not in base_models + [target]]

    X, y = res[base_models+ens_models], res[target]

    # Generate summary and store
    # _, errors, errors_summary = apply_and_summarize_metrics(res, y, base_models + ens_models, 0)
    # print('heyy')
    # display_summary(errors_summary, outpath=os.path.join(res_path, 'errors_summary.html'))
    # print(errors.shape, errors.dropna().shape)
    # print(errors.isna())
    # print('ssdsa')
    # errors_summary_24, mse_list = err_per_step(errors, base_models + ens_models, 24, res_path)
    # print(mse_list.shape, mse_list.dropna().shape)




    # Calculations
    # corr_ = res.corr()
    # error = X_train.sub(y_train, axis=0)
    # se =  pd.DataFrame(df_train)
    # se = se.sub(df[target], axis=0)
    # se.drop(columns=[target], inplace=True)
    # se = se.apply(lambda x: x**2)

    # # Store data summary
    # name = csv_file.split('.')[0].split('/')[-1]
    # out_dir = f"{out_dir}/{name}"
    # os.makedirs(out_dir, exist_ok=True)

    # # Create a PDF to store all plots
    # pdf_path = f"{out_dir}/all_plots.pdf"
    # with PdfPages(pdf_path) as pdf:

    #     generate_pairplot(df_train, pdf, target=target)
    #     generate_pairplot_error(error, pdf)
    #     plot_correlation_matrix(corr_, pdf)
    #     plot_group_by(se, models, target, pdf, ylabel='SE', group='hour')
    #     plot_group_by(se, models, target, pdf, ylabel='SE', group='month')
    #     plot_group_by(se, models, target, pdf, ylabel='SE', group='day_of_week')
    #     plot_by_two_groups(se, models, target, pdf, ylabel='SE', group1='hour', group2='day_of_week')
    #     plot_by_two_groups(se, models, target, pdf, ylabel='SE', group1='month', group2='year')

    #     # plot autocorrelation
    #     plot_autocorrelation(df_train, target, models, pdf)

    # step = 24
    # abs_errors = apply_metrics_to_df(results_combined[test_file], results_combined[test_file]['BQ'], OG_MODELS,ENS_MODELS, metrics={'abs_error': calculate_abs_error})
    # abs_errors.drop(['BQ']+ENS_MODELS+OG_MODELS+[f'M{n}_abs_error' for n in range(2, 21) if n !=4], axis=1, inplace=True)
    # abs_errors['step_div'] = [idx % step for idx in range(abs_errors.shape[0])]
    # abs_errors = abs_errors.groupby('step_div').mean()
    # abs_errors.shape
    # plt.figure(figsize=(20, 10))
    # plt.plot(abs_errors, label=abs_errors.columns)
    # plt.legend()
    # plt.show()

    # Select best model in base models, selecting the best base model

    # Generate plots for ensemble models and best base model

    # Duration and period of best ensemble method being best

    
    ### Coefficients

    # Average coefficient and std for each coef
    
    # plot coef for each Model


