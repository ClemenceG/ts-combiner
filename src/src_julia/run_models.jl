# include("./data.jl")
# include("./Utils.jl")
include("./models.jl")
include("./data_utils.jl")
include("./res_utils.jl")
import Dates: DateTime
using ArgParse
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
    base_models = filter(c -> c!= "date" && c != config[:target], names(df))
    n = size(df_train_valid, 1)
    if n==0
        return # No data to train on
    end
    print(typeof(config[:train_ratio]))
    print()
    end_train = get(config, :end_train_idx, Int(floor(n * config[:train_ratio])))
    println("Running for $n rows\nEnd train: $end_train")

    # Store Base Model Predictions
    store_base_predictions(df_train_valid, config, i, end_train)

    # Prep Data for Training
    X, y = split_target(df_train_valid, config[:target])

    X_pred, y_pred = split_target(df[n+1:end, :], config[:target])
    println("X: ", size(X), " y: ", size(y))
    println("X_pred: ", size(X_pred))    

    coefs = Dict{Symbol, DataFrame}()
    insample_res = Dict{Symbol, DataFrame}()
    results = Dict{Symbol, DataFrame}()
    last_insample = Dict{Symbol, DataFrame}()
    last_preds = Dict{Symbol, DataFrame}()
    insample_indices = []
    oosample_indices = []
    
    for name in config[:julia_models]
        run_name, model_fn, params = get_model_attrbs(name, X, y, config)
        # println("-----------------Running model: $run_name-----------------")

        if get(config, :run, true)
            adap_update = get(config, :adap_update, 1.0)
            insample_res[run_name], results[run_name], coefs[run_name], insample_indices, oosample_indices = run_train_test(model_fn, df_train_valid, X, y, params, base_models, config[:step], config[:train_window], end_train, adap_update)
            println("$run_name model done")
            
            last_coefs = collect(coefs[run_name][end, base_models])
            if size(X_pred, 1) != 0
                println("Predicting values without groundtruth")
                X_pred = [X_pred ones(size(X_pred, 1))]
                base_models = filter(c -> c != "date", names(coefs[run_name]) )
                preds = predict(last_coefs, X_pred)
                last_preds[run_name] = format_results(preds, df[n+1:end, :date])                
            end
            print(config[:train_window])
            n_insample = min(config[:train_window], end_train)
            X_last_insample = X[max(end-n_insample+1, 1):end, :]
            println("LAST TWWWWW: ", n_insample, " ", size(X_last_insample))
            last_insample[run_name] = format_results(predict(last_coefs, X_last_insample), df_train_valid[max(1, end-n_insample+1):end, :date])

            # last_insample[run_name] = format_results(predict(last_coefs, [X_last_insample ones(size(X_last_insample, 1))]), df_train_valid[max(1, end-tw+1):end, :date])
        end

    end

    if get(config, :run, true) 
        out_dict = 
            Dict("coefs" => coefs, 
                "in-sample predictions" => insample_res,
                "last in-sample" => last_insample)
        if !(n == end_train)
            out_dict["out-of-sample predictions"] = results
        end
        if size(X_pred, 1) != 0
            out_dict["last predictions"] = last_preds
        end

        store_coefs_results(out_dict,
                     df_train_valid, config[:final_output], insample_indices, oosample_indices; target_name=get(config, :target, "BQ"), additional_path_str= string(i-1))
    end
end


function run_train_test(model_fn::Function, df::DataFrame, 
    X::Array, y::Vector, params, base_models, step, train_window, end_train, adap_update=1.0)
    """
    For each step:
    - Training Model Function for one split of data
    - Predict until the next step
    """
    println("X", names(df))
    n = size(X, 1)
    static = step <= 0 

    step = step <= 0 ? n - end_train + 1 : step
    train_window = train_window <= 0 ? n : train_window

    n_oosample = n - end_train
    if n_oosample == 0
        println("Training on Whole Set")
        tot_iters = 1
        n_insample = min(train_window, end_train)

        # end_train = 0
        steps = [n]

        insample_results = Vector{Float64}(undef, n_insample)
        insample_dates = df[end-n_insample:end, :].date
    else
        tot_iters = div(n - end_train, step) + 2 # +1 for the last step
        n_insample = static ? min(end_train, train_window) : min(train_window, step) 

        steps = collect(1:(tot_iters-1))
        steps = end_train .+  (steps .- 1) .* step
        if ((n - end_train % step) != 0)
            push!(steps, n)
        end
        println("Steps: ", length(steps))
        println("INSAMPLE: ", n_insample, "TRAIN WINDOW: ", train_window, "STEP LEN:", size(steps))
        
        # Assumption: if step < train_window, then enough to represent the data
        tot_n_insample = n_insample*(length(steps)-2) + min(end_train, n_insample) # Consider that the first iteration is not necessarily a full training window
        println("Total Insample: ", tot_n_insample)

        insample_results = Vector{Float64}(undef, tot_n_insample)
        insample_dates = Vector{DateTime}(undef, tot_n_insample)
    
    end
    println("INSAMPLE RESULTS", size(insample_results), size(insample_dates))
    results = Vector{Float64}(undef,n_oosample)
    coefs = Matrix{Float64}(undef, tot_iters, size(X, 2) + 1)
    coef_dates = Vector{DateTime}(undef, tot_iters)
    insample_indices, oosample_indices = [], []

    println("Steps: ", length(steps))
    insample_idx = 1
    for (i, cntr) in enumerate(steps)
        # println("Running for training until: ", cntr)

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
            println("Skipping prediction for final estimation")
            continue
        end
        # Out of sample prediction
        if end_train == n
            # X_test = X
            results = Vector{Float64}(undef, 0)
            
        else
            pred_indices = cntr+1:min(cntr+step, n)
            X_test = [X[pred_indices, :] ones(size(pred_indices, 1))]
            
            preds = predict(curr_coefs, X_test)
            results[pred_indices .- end_train] .= preds
            push!(oosample_indices, collect(pred_indices)...)

        end

        # In sample prediction
        X_insample = X_train[max(end-(min(n_insample, cntr)-1), 1):end, :]
        next_idx = insample_idx + size(X_insample, 1)-1
        # println("Insample: ", size(X_insample), " for training until ", df[cntr, :date])
        # print("n_insample: ", n_insample, "cntr ", cntr)
        # println("Insample: ", insample_idx, "Next idx: ", next_idx)

        # println("Insample size", (i-1)*n_insample+1, i*n_insample+1, size(insample_results[(i-1)*n_insample+1:i*n_insample+1]))
        insample_results[insample_idx:next_idx] = predict(curr_coefs, X_insample)
        insample_dates[insample_idx:next_idx] = df[max((cntr-n_insample+1), 1):cntr, :].date
        # println("COLLECTION", typeof(collect(insample_idx:next_idx)), size(collect(insample_idx:next_idx)))
        push!(insample_indices, collect(insample_idx:next_idx)...)

        insample_idx = next_idx+1

    end
    # println(end_train, n)
    results = format_results(results, df.date[end_train+1:end])
    println("Results: ", size(results))
    
    insample_results = format_results(insample_results, insample_dates)
    println("Insample: ", size(insample_results))
    
    cols = copy(base_models)

    push!(cols, "intercept")
    print(typeof(cols),cols)
    coefs = DataFrame(coefs, cols)
    coefs.date = coef_dates
    println("Coefs: ", size(coefs))
    # coefs[:, :date] = coef_dates
    @assert sum([count(ismissing,col) for col in eachcol(coefs)]) == 0
    @assert sum([count(ismissing,col) for col in eachcol(insample_results)]) == 0
    @assert sum([count(ismissing,col) for col in eachcol(results)]) == 0
    println(length(insample_indices), " ", length(oosample_indices))
    println(size(insample_results), " ", size(results))
    @assert length(insample_indices) == size(insample_results, 1)
    @assert length(oosample_indices) == size(results, 1)

    println("------------------------------\n------------------------------\nResults: ", first(results, 5))
    return insample_results, results, coefs, insample_indices, oosample_indices
end

function format_results(results, dates)
    return DataFrame(date=dates, prediction=results)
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
function store_base_predictions(df, config, i, end_train_idx::Int)
    if end_train_idx == size(df, 1)
        end_train_idx = 0
    end
    path =  config[:final_output]
    mkpath(path)
    # res_df = DataFrame(df)
    
    write(joinpath(path, "$(i-1) Base Model Predictions.csv"), df[end_train_idx+1:end, :])
    println("------------------------------\nResults stored for: base model")
    # println(first(res_df, 5))
    println("Base results saved to $(path)/$(i-1) Base Model Predictions.csv")
end

function store_coefs_results(storing::Dict{String, Dict{Symbol, DataFrame}}, df::DataFrame, path::String, insample_indices::Vector, oosample_indices::Vector; target_name::String="BQ", additional_path_str::String="")

    cols = filter(c -> c != target_name && c != "date", names(df))
    push!(cols, "intercept")

    target = df[:, target_name]
    if haskey(storing, "out-of-sample predictions")
        res_index = size(df, 1) - size(storing["out-of-sample predictions"][collect(keys(storing["out-of-sample predictions"]))[1]], 1) + 1
        target = df[res_index:end, target_name]
    end
    

    # split_str = "$(config[:train_ratio])" 
    # print(config[:final_output])  
    # path = joinpath(config[:output_path], "$(config[:name])_$(split_str)_$(config[:train_window])_$(config[:step])_$(config[:split_day])/")
    mkpath(path)
    println("------------------------------\n------------------------------\nColumns: ", cols)
    
    to_store = Dict{String, Tuple{String, Dict{Symbol, DataFrame}}}()
    for (folder, res) in storing
        # println(typeof(res))
        to_store[folder] = (joinpath(path, folder), res)
        mkpath(joinpath(path, folder))
    end


    errors = Dict{String, Vector}()
    errors_summary = Dict{String, Vector}()
    print(keys(to_store["coefs"]))
    for model_name in keys(storing["coefs"])
        for (name, (folder_path, val_dict)) in to_store
            println("Storing: ", name, " for model: ", model_name)
            if !haskey(val_dict, model_name)
                println("Skipping: ", model_name)
                continue
            end
            curr_res = val_dict[model_name]
            write(joinpath(folder_path, "$(additional_path_str)_$(model_name).csv"), curr_res)

            if name == "out-of-sample predictions" || name == "in-sample predictions"
                if !haskey(errors, name)
                    errors[name] = []
                    errors_summary[name] = []
                end
                rename!(curr_res,:prediction => Symbol(model_name))
                indices = name == "out-of-sample predictions" ? oosample_indices : insample_indices
                target = df[indices, target_name]
                _,curr_errors, curr_errors_summary = apply_and_summarize_metrics(curr_res, target, [Symbol(model_name)])

                push!(errors[name], curr_errors)
                push!(errors_summary[name], curr_errors_summary)
            end

        end
    end

    for (name, errors_combined) in errors
        errors_summaries_list = errors_summary[name]
        # println("Errors: ", errors_summaries_list)
        curr_err_summ = vcat(errors_summaries_list...)
        # curr_err = vcat(errors_combined...)
        
        println("Errors: ", first(curr_err_summ,5))
        errors_path = joinpath(joinpath(path, name), "$(additional_path_str)_errors.csv")
        println("Errors path: ", errors_path)
        if !isfile(errors_path)
            write(errors_path, curr_err_summ)
            println("Stored errors to $(errors_path)")
        else
            past_err_df = DataFrame(File(errors_path))
            errors_combined_df = vcat(past_err_df, curr_err_summ)
            write(errors_path, errors_combined_df)
            println("Stored combined errors with previous saved to $(errors_path)")
        end
    
    end
    return
end




function main()
    # if length(ARGS) < 3
    #     @error "Incorrect number of arguments"
    #     exit(1)
    # end
    parser = ArgParseSettings()
    # optional_arg_info = Dict(
    #     "train_file" => ("f", "Path to the training data file"),
    #     "train_ratio" => ("r", "Ratio of data to train on"),
    #     "out_dir" => ("o", "Output directory"),
    #     "name" => ("n", "Name of the output directory"),
    #     "train_window" => ("w", "Size of the training window"),
    #     "adap_update" => ("a", "Adaptive update for coefficients"),
    #     "split_day" => ("s", "Day to split the data"),
    #     "step" => ("t", "Step size for training")
    # )
    @add_arg_table parser begin
        "config_file"
            help = "config file"
            arg_type = String
            required = true
        "--data_file", "-f"
            help = "Path to the training data file"
            arg_type = String
            default = ""
        "--train_ratio", "-r"
            help = "Ratio of data to train on"
            arg_type = String
            default = ""
        "--out_dir", "-o"
            help = "Output directory"
            arg_type = String
            default = ""
        "--name", "-n"
            help = "Name of the output directory"
            arg_type = String
            default = ""
        "--train_window", "-w"
            help = "Size of the training window"
            arg_type = String
            default = ""
        "--adap_update", "-a"
            help = "Adaptive update for coefficients"
            arg_type = String
            default = ""
        "--split_day", "-t"
            help = "Day to split the data"
            arg_type = String
            default = ""
        "--step", "-s"
            help = "Step size for training"
            arg_type = String
            default = ""
    end

    ARGS = parse_args(parser)
    # parsed_args = parse_commandline()
    println("Parsed args:")
    for (arg,val) in ARGS
        println("  $arg  =>  $val")
    end
    # config_file, data_file, train_ratio = ARGS["config_file"], ARGS["data_file"], ARGS["train_ratio"]
    # @info "config file: $config_file, data file: $data_file, train ratio: $train_ratio"
    # config_file, data_file, train_ratio, out_dir, name, train_window = ARGS[1], ARGS[2], ARGS[3], ARGS[4], ARGS[5], ARGS[6]
    # adap_update, split_day, step = ARGS[7], ARGS[8], ARGS[9]
    # config_file = pop!(ARGS, "config_file")
    config_file = ARGS["config_file"]
    @info "Config File: $config_file"

    df, config = load_data_and_config(config_file; data_file=ARGS["data_file"], train_ratio=ARGS["train_ratio"],
        out_dir=ARGS["out_dir"], name=ARGS["name"], train_window=ARGS["train_window"], adap_update=ARGS["adap_update"],
        split_day=ARGS["split_day"], step=ARGS["step"])

    # df, config = load_data_and_config(config_file, data_file, out_dir, name, train_ratio, train_window, adap_update, split_day, step)

    println("-------------------------------Configurations-----------------------------")
    println(config)
    out_fp = config[:final_output]

    println("-------------------------------Output directory: $out_fp-----------------------------")
    dfs = get_data_splits(df, config)
    for (i, df) in enumerate(dfs)
        run_models(i, df, config)
    end
    println("--------------------------------------------------------------------------------")
    println("------------------------------- Finished Julia Run -----------------------------")
    println("--------------------------------------------------------------------------------")


end

main()