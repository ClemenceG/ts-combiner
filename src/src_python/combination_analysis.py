import sys
# from src.src_python.res_utils import apply_and_summarize_metrics, summarize_df, summarize_metrics, apply_metrics_to_df, display_summary, convert_metric_names, read_results, read_coefs, get_nb_splits, convert_model_names
from res_utils import read_results, get_nb_splits
import os



if __name__  == "__main__":
    in_path = sys.argv[1]
    print(in_path)
    
    res_path = os.path.join(in_path, 'results')
    coef_path = os.path.join(in_path, 'coefs')
    error_path = os.path.join(in_path, 'errors')
    nb_splits = get_nb_splits(res_path)

    res = read_results(res_path)
    print(res)

    # Generate summary and store

    # Select best model in base models, selecting the best base model

    # Generate plots for ensemble models and best base model

    # Duration and period of best ensemble method being best

    
    ### Coefficients

    # Average coefficient and std for each coef
    
    # plot coef for each Model


