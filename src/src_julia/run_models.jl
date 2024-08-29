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
        model_name = Symbol(name)
        params = Dict()
    elseif typeof(name) <: Dict
        println("Getting hyperparameters")
        run_name = collect(keys(name))[1]
        model_name = Symbol(name[run_name][:name])
        params = name[run_name][:params]
    else
        error("Model name must be a string or dict")
    end

    println("Running model: $model_name")

    model_fn = get_model(model_name)
    
    return run_name, model_fn, params
    
end

function run_models(i, df, config, train_ratio)
    """
    Run models for each group of data
    - gets model attributes
    - Tune if specified
    - Store results and coefficients
    - Generates HTML summary
    """
    target = get(config, :target, "BQ")
    X, y = split_target(df, target)
    n = size(X, 1)
    

    end_train = Int(floor(n * train_ratio))
    println("Running for $n rows\nEnd train: $end_train")

    # Store Base Model Predictions
    store_base_predictions(df, config, i, end_train)


    step = config[:step] <= 0 ? n - end_train + 1 : config[:step]
    train_window = config[:train_window] <= 0 ? n : config[:train_window]

    

    coefs = Dict{Symbol, Matrix{Float64}}()
    results = Dict{Symbol, Vector{Float64}}()
    coef_dates = Vector{DateTime}()
    results_dates = df[end_train+1:end, :date]


    for name in config[:models]
        println("Running model: $name")
        run_name, model_fn, params = get_model_attrbs(name, X, y, config)
        if get(config, :run, true)
            adap_update = get(config, :adap_update, 1.0)
            results[run_name], coefs[run_name], coef_dates = run_train_test(model_fn, df, X, y, params, step, train_window, end_train, adap_update)
            println("$name model done")
        end
    end

    if get(config, :run, true) 
        store_coefs_results(coefs, results, config, coef_dates, results_dates, df, i, y[end_train+1:end])
    end
end


function run_train_test(model_fn, df, X, y, params, step, train_window, end_train, adap_update=1.0)
    """
    For each step:
    - Training Model Function for one split of data
    - Predict until the next step
    """
    n = size(X, 1)
    tot_iters = div(n - end_train, step) + 1
    coefs = Matrix{Float64}(undef, tot_iters, size(X, 2) + 1)
    results = Vector{Float64}(undef, n - end_train)
    coef_dates = Vector{DateTime}(undef, tot_iters)
    for i in 1:tot_iters
        
        cntr = end_train + (i - 1) * step

        train_indices = max(cntr - train_window + 1, 1):cntr
        X_train, y_train = X[train_indices, :], y[train_indices]
        curr_coefs = model_fn(X_train, y_train; params...)

        curr_coefs = 0 <= adap_update <= 1 && i > 1 ? coefs[i-1, :] * (1 - adap_update) + curr_coefs * adap_update : curr_coefs

        coefs[i, :] = curr_coefs

        # coefs[i, end] = mean(y_train)  # Example intercept handling
        coef_dates[i] = df.date[cntr]
        
        pred_indices = cntr+1:min(cntr+step, n)
        X_test = [X[pred_indices, :] ones(size(pred_indices, 1))]
        preds = predict(curr_coefs, X_test)
        # println(pred_indices)
        # println(size(X_train))
        # println(size(X_test))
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

function store_coefs_results(coefs, results, config, coef_dates, results_dates, df, i, target::Vector)

    cols = filter(c -> c != get(config, :target, "BQ") && c != "date", names(df))
    push!(cols, "intercept")
    
    split_str = "$(config[:train_ratio])"   
    path = joinpath(config[:output_path], "$(config[:name])_$(split_str)_$(config[:train_window])_$(config[:step])_$(config[:split_day])/")
    mkpath(path)
    println("------------------------------\n------------------------------\nColumns: ", cols)
    for (model_name, model_coefs) in coefs
        coef_path = joinpath(path, "coefs")
        mkpath(coef_path)
        coefs_df = DataFrame(model_coefs, cols)
        coefs_df[:, :date] = coef_dates
        write(joinpath(coef_path, "$(i-1)_$(model_name)_coefs.csv"), coefs_df)
        println("------------------------------\nCoefs stored for: ", model_name, size(coefs_df))
        println(first(coefs_df, 5))
        println("$(model_name) coefs saved to $(path)/$(i-1)_$(model_name)_coefs.csv")
    end
    
    res_path = joinpath(path, "results")
    errors_path = joinpath(path, "errors")
    mkpath(res_path)
    mkpath(errors_path)

    errors_combined = []
    errors_summaries_list = []

    for (model_name, curr_res) in results
        @show typeof(curr_res)
        @show model_name

        res_df = DataFrame(date=results_dates, prediction=curr_res)
        write(joinpath(res_path, "$(i-1)_$(model_name).csv"), res_df)
        println("Results stored for: $model_name, size: ", size(res_df))
        println(first(res_df, 5))
        println("$(model_name) results saved to $(res_path)/$(i-1)_$(model_name)_results.csv")

         # Apply metrics and summarize
        rename!(res_df,:prediction => model_name)
        # metrics, errors, errors_summary = apply_and_summarize_metrics(res_df, target, [Symbol(model_name)])
    
        # push!(errors_combined, errors)
        # println(errors_summary)
        println(size(target), size(res_df))
        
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
        println("Errors saved to $(errors_path)/$(i-1)_errors.csv")
    else
        past_err_df = DataFrame(File(joinpath(errors_path, "$(i-1)_errors.csv")))
        println(names(past_err_df))
        println(names(curr_err_summ))
        errors_combined_df = vcat(past_err_df, curr_err_summ)
        write(joinpath(errors_path, "$(i-1)_errors.csv"), errors_combined_df)
        println(first(errors_combined_df, 10))
        println("Errors combined with previous saved to $(errors_path)/$(i-1)_errors.csv")
    end
    # res_df = DataFrame(results)
    # res_df = hcat(last(df, size(res_df, 1)), res_df)
    # @show first(res_df, 5)
    # CSV.write(joinpath(path, "$(i-1)_julia_results.csv"), res_df)
    # @info "Results saved to $(path)/$(i-1)_julia_results.csv"
    return
end




function main()
    if length(ARGS) < 3
        @error "Incorrect number of arguments"
        exit(1)
    end

    config_file, data_file, train_ratio, out_dir, name, train_window = ARGS[1], ARGS[2], ARGS[3], ARGS[4], ARGS[5], ARGS[6]
    adap_update = ARGS[7]

    df, config, train_ratio_config = load_data_and_config(config_file, data_file)
    train_ratio = train_ratio == "" ? train_ratio_config : parse(Float64, train_ratio)
    out_dir = out_dir == "" ? config[:output_path] : out_dir
    name = name != "" && name[end-4:end] == ".csv" ? name : name[1:end-4]
    name = name == ""  ? config[:name] : name
    
    train_window = train_window == "" ? config[:train_window] : parse(Int, train_window)

    config[:output_path] = out_dir
    config[:train_ratio] = train_ratio
    config[:name] = name
    config[:train_window] = train_window
    config[:split_str] = string(train_ratio)
    @info "Config File: $config"
    if adap_update != ""
        config[:adap_update] = parse(Float64, adap_update)
    end
    
    println("-------------------------------Output directory: $name-----------------------------")
    dfs = get_data_splits(df, config)

    for (i, df) in enumerate(dfs)
        run_models(i, df, config, train_ratio)
    end


end

main()