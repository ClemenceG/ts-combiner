# include("./data.jl")
# include("./Utils.jl")
include("./models.jl")
include("./data_utils.jl")
include("./res_utils.jl")
import Dates: DateTime
using DataFrames
import CSV: write, File
using .DataUtils
using .MyModels
import .CalculateMetrics: apply_and_summarize_metrics
 

function get_model_attrbs(name, X, y, config)
    """
    Get model attributes:
    - Model name
    - Model parameters
    - Run name
    Tune if specified in config
    """
    if typeof(name) <: String
        run_name = Symbol(name)
        model_name = name
        params = Dict()
    elseif typeof(name) <: Dict
        println("Getting hyperparameters")
        run_name = collect(keys(name))[1]
        model_name = name[run_name][:name]
        params = name[run_name][:params]
    else
        error("Model name must be a string or dict")
    end

    println("Running model: $model_name")

    model_fn = get_model(model_name)
    
    return run_name, model_fn, params
    
end

function run_models(i, df, config)
    """
    Run models for each group of data
    - gets model attributes
    - Tune if specified
    - Store results and coefficients
    - Generates HTML summary
    """


    df_train_valid = dropmissing(df)
    n = size(df_train_valid, 1)
    if n==0
        return # No data to train on
    end
    end_train = haskey(config, :train_last_date) ? config[:train_last_date] : Int(floor(n * config[:train_ratio]))
    println("Running for $n rows\nEnd train: $end_train")

    # Store Base Model Predictions
    store_base_predictions(df_train_valid, config, i, end_train)

    # Prep Data for Training
    step = config[:step] <= 0 ? n - end_train + 1 : config[:step]
    train_window = config[:train_window] <= 0 ? n : config[:train_window]


    X, y = split_target(df_train_valid, config[:target])

    X_pred, y_pred = split_target(df[n+1:end, :], config[:target])
    println("X: ", size(X), " y: ", size(y))
    println("X_pred: ", size(X_pred))    

    coefs = Dict{Symbol, Matrix{Float64}}()
    results = Dict{Symbol, Vector{Float64}}()
    preds = Dict{Symbol, Vector{Float64}}()
    coef_dates = Vector{DateTime}()
    results_dates = end_train != n ? df_train_valid[end_train+1:end, :date] : df_train_valid[:, :date]
    # 
    for name in config[:julia_models]
        run_name, model_fn, params = get_model_attrbs(name, X, y, config)
        # println("-----------------Running model: $run_name-----------------")

        if get(config, :run, true)
            adap_update = get(config, :adap_update, 1.0)
            results[run_name], coefs[run_name], coef_dates = run_train_test(model_fn, df_train_valid, X, y, params, step, train_window, end_train, adap_update)
            println("$run_name model done")
            if size(X_pred, 1) != 0
                println("Predicting values without groundtruth")
                X_pred = [X_pred ones(size(X_pred, 1))]
                preds[run_name] = predict(coefs[run_name][end,:], X_pred)
            end
        end
    end
    

    if get(config, :run, true) 
        y_valid = end_train != n ? y[end_train+1:end] : y
        store_coefs_results(coefs, results, config, preds, coef_dates, results_dates, df, i, y_valid)
    end
end


function run_train_test(model_fn, df, X, y, params, step, train_window, end_train, adap_update=1.0)
    """
    For each step:
    - Training Model Function for one split of data
    - Predict until the next step
    """
    n = size(X, 1)
    tot_preds = n - end_train
    if tot_preds == 0
        println("Training on Whole Set")
        tot_iters = 1
        tot_preds = n
        results = Vector{Float64}(undef,tot_preds)
        end_train = 0
        steps = [n]
    else
        tot_iters = div(n - end_train, step) + 2 # +1 for the last step

        results = Vector{Float64}(undef,tot_preds)
        steps = collect(1:(tot_iters-1))
        steps = end_train .+  (steps .- 1) .* step
        if ((n - end_train % step) != 0)
            push!(steps, n)
        end
    end
    coefs = Matrix{Float64}(undef, tot_iters, size(X, 2) + 1)
    coef_dates = Vector{DateTime}(undef, tot_iters)

    println("Steps: ", steps)

    for (i, cntr) in enumerate(steps)
        println("Running for training until: ", cntr)

        train_indices = max(cntr - train_window + 1, 1):cntr
        X_train, y_train = X[train_indices, :], y[train_indices]

        if cntr - train_window + 1 > 0
            @assert size(X_train, 1) == train_window
        end
        curr_coefs = model_fn(X_train, y_train; params...)

        curr_coefs = 0 <= adap_update <= 1 && i > 1 ? coefs[i-1, :] * (1 - adap_update) + curr_coefs * adap_update : curr_coefs

        coefs[i, :] = curr_coefs

        # coefs[i, end] = mean(y_train)  # Example intercept handling
        coef_dates[i] = df.date[cntr]
        
        if (n!=end_train && cntr ==n)
            continue
        end
        
        pred_indices = cntr+1:min(cntr+step, n)
        X_test = [X[pred_indices, :] ones(size(pred_indices, 1))]

        preds = predict(curr_coefs, X_test)
        results[pred_indices .- end_train] .= preds
    end

    return results, coefs, coef_dates
end


function tune_model(model_name, params, X, y)
    """
    Tuning function, not implemented for Julia
    """
    tune_fn = get_tune_fn(model_name)
    best_params = tune_fn(X, y, params)
    return best_params
end

"""
Store Infomation:
- Store base model predictions
- Store coefficients and combination predictions
- Store errors
"""
function store_base_predictions(df, config, i, end_train)
    if end_train == size(df, 1)
        end_train = 0
    end
    path = joinpath(config[:output_path], "$(config[:name])_$(config[:train_ratio])_$(config[:train_window])_$(config[:step])_$(config[:split_day])/")
    mkpath(path)
    res_path = joinpath(path, "results")
    mkpath(res_path)
    # res_df = DataFrame(df)
    
    write(joinpath(res_path, "$(i-1)_base.csv"), df[end_train+1:end, :])
    println("------------------------------\nResults stored for: base model")
    # println(first(res_df, 5))
    println("Base results saved to $(path)/$(i-1)_base_results.csv")
end

function store_coefs_results(coefs, results, config, preds, coef_dates, results_dates, df, i, target::Vector)

    cols = filter(c -> c != get(config, :target, "BQ") && c != "date", names(df))
    push!(cols, "intercept")
    
    split_str = "$(config[:train_ratio])"   
    path = joinpath(config[:output_path], "$(config[:name])_$(split_str)_$(config[:train_window])_$(config[:step])_$(config[:split_day])/")
    mkpath(path)
    println("------------------------------\n------------------------------\nColumns: ", cols)
    
    coef_path = joinpath(path, "coefs")
    mkpath(coef_path)
    res_path = joinpath(path, "results")
    mkpath(res_path)

    if preds != Dict()  
        pred_path = joinpath(path, "predictions")
        mkpath(pred_path)
        pred_index = size(df, 1) - size(preds[collect(keys(preds))[1]], 1) + 1
        preds_dates = df[pred_index:end, :date]
    end
    errors_path = joinpath(path, "errors")
    mkpath(errors_path)

    errors_combined = []
    errors_summaries_list = []

    for (model_name, curr_res) in results

        # Store Coefficients
        coefs_df = DataFrame(coefs[model_name], cols)
        coefs_df[:, :date] = coef_dates
        write(joinpath(coef_path, "$(i-1)_$(model_name)_coefs.csv"), coefs_df)
        println("------------------------------\nCoefs stored for: ", model_name, size(coefs_df))
        println(first(coefs_df, 5))
        println("$(model_name) coefs saved to $(path)/$(i-1)_$(model_name).csv")

        # Store Results
        res_df = DataFrame(date=results_dates, prediction=curr_res)
        write(joinpath(res_path, "$(i-1)_$(model_name).csv"), res_df)
        println("Results stored for: $model_name, size: ", size(res_df))
        println(first(res_df, 5))
        println("$(model_name) results saved to $(res_path)/$(i-1)_$(model_name).csv")

        # Store Predictions
        if haskey(preds, model_name)
            pred_df = DataFrame(date=preds_dates, prediction=preds[model_name])
            write(joinpath(pred_path, "$(i-1)_$(model_name).csv"), pred_df)
            println("Predictions stored for: $model_name, size: ", size(pred_df))
            println(first(pred_df, 5))
            println("$(model_name) predictions saved to $(pred_path)/$(i-1)_$(model_name).csv")
        end
         # Apply metrics and summarize
        rename!(res_df,:prediction => model_name)
        # metrics, errors, errors_summary = apply_and_summarize_metrics(res_df, target, [Symbol(model_name)])
    
        # push!(errors_combined, errors)
        # println(errors_summary)
        # println(size(target), size(res_df))
        
        # push!(errors_summaries_list, errors_summary)
        # CSV.write(joinpath(errors_path, "$(i)_$(model_name)_errors.csv"), errors_summary)
 
        # println("------------------------------\nResults stored for: ", model_name, size(res_df))
        # println(first(res_df, 5))
        # println("$(model_name) results saved to $(path)/$(i-1)_$(model_name)_results.csv")
    end
    combined_res = DataFrame(results)
    _, _, curr_err_summ = apply_and_summarize_metrics(combined_res, target, names(combined_res))
   
    if !isfile(joinpath(errors_path, "$(i-1)_errors.csv"))
        write(joinpath(errors_path, "$(i-1)_errors.csv"), curr_err_summ)
        println("Stored errors to $(errors_path)/$(i-1)_errors.csv")
    else
        past_err_df = DataFrame(File(joinpath(errors_path, "$(i-1)_errors.csv")))
        errors_combined_df = vcat(past_err_df, curr_err_summ)
        write(joinpath(errors_path, "$(i-1)_errors.csv"), errors_combined_df)
        println("Stored combined errors with previous saved to $(errors_path)/$(i-1)_errors.csv")
    end
    
    return
end




function main()
    if length(ARGS) < 3
        @error "Incorrect number of arguments"
        exit(1)
    end

    config_file, data_file, train_ratio, out_dir, name, train_window = ARGS[1], ARGS[2], ARGS[3], ARGS[4], ARGS[5], ARGS[6]
    adap_update, split_day, step = ARGS[7], ARGS[8], ARGS[9]
    @info "Config File: $config_file"

    df, config = load_data_and_config(config_file, data_file, out_dir, name, train_ratio, train_window, adap_update, split_day, step)

    println("-------------------------------Configurations-----------------------------")
    println(config)

    println("-------------------------------Output directory: $name-----------------------------")
    dfs = get_data_splits(df, config)
    for (i, df) in enumerate(dfs)
        run_models(i, df, config)
    end
    println("--------------------------------------------------------------------------------")
    println("------------------------------- Finished Julia Run -----------------------------")
    println("--------------------------------------------------------------------------------")


end

main()