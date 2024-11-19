# include("./data.jl")
# include("./Utils.jl")
include("./src_julia/models.jl")
include("./src_julia/data_utils.jl")
include("./src_julia/res_utils.jl")
import Dates: DateTime
using ArgParse
using DataFrames
import CSV: write, File
using .DataUtils
using .MyModels
import .CalculateMetrics: apply_and_summarize_metrics
 
function get_model_attrbs(name::Dict)
    # println("Getting hyperparameters")
    run_name = collect(keys(name))[1]
    model_name = name[run_name][:name]

    model_fn = get_model(model_name)
    return run_name, model_fn, name[run_name][:params]

end

function get_model_attrbs(name::String)
    """
    Get model attributes:
    - Model name
    - Model parameters
    - Run name
    Tune if specified in config
    """
    println("runing")
    return Symbol(name), get_model(name), Dict()
    
end

function run_models(i::Int, df::DataFrame, config::Dict{Symbol, Any})
    """
    Run models for each group of data
    - gets model attributes
    - Tune if specified
    - Store results and coefficients
    - Generates HTML summary
    """


    df_train_valid = dropmissing(df)
    base_models = filter(c -> c!= "date" && c != config[:target], names(df))
    # weight_names = push!(weight_names, "intercept")
    n = size(df_train_valid, 1)
    if n==0
        return # No data to train on
    end
    
    
    end_train = get(config, :end_train_idx, Int(floor(n * config[:train_ratio])))
    println("Running for $n rows\nEnd train: $end_train")

    # Store Base Model Predictions
    base_df = end_train == size(df, 1) ? df : df[end_train+1:end, :]
    store_df(base_df, config[:final_output], "$(i-1)_Base Model Predictions")

    # Prep Data for Training
    X, y = split_target(df_train_valid, config[:target])

    X_pred, _ = split_target(df[n+1:end, :], config[:target])
    println("X with realization: ", size(X), " y: ", size(y))
    println("X without realizations: ", size(X_pred))    

    coefs = Dict{Symbol, DataFrame}()
    insample_res = Dict{Symbol, DataFrame}()
    results = Dict{Symbol, DataFrame}()
    last_insample = Dict{Symbol, DataFrame}()
    last_preds = Dict{Symbol, DataFrame}()
    insample_indices = []
    oosample_indices = []
    adap_update = get(config, :adap_update, 1.0)
    for name in config[:julia_models]
        run_name, model_fn, params = get_model_attrbs(name)
        
        println("Running model: $run_name...")
        # println("-----------------Running model: $run_name-----------------")

        if get(config, :run, true)
            
            insample_res[run_name], results[run_name], coefs[run_name], insample_indices, oosample_indices = run_train_test(model_fn, df_train_valid, X, y, params, config[:target], config[:step], config[:train_window], end_train, adap_update)
            
            last_coefs = collect(coefs[run_name][end, base_models])
            if size(X_pred, 1) != 0
                println("Predicting values without groundtruth...")
                # base_models = filter(c -> c != "date", names(coefs[run_name]))
                preds = predict(last_coefs, X_pred)
                last_preds[run_name] = format_results(preds, df[n+1:end, :date])                
            end

            n_insample = min(config[:train_window], end_train)
            X_last_insample = X[max(end-n_insample+1, 1):end, :]
            if size(X_last_insample, 1) != 0
                println("Size of Predictions without groundtruth: ", size(X_last_insample))
                last_insample[run_name] = format_results(predict(last_coefs, X_last_insample), df_train_valid[max(1, end-n_insample+1):end, :date])
            end

            # last_insample[run_name] = format_results(predict(last_coefs, [X_last_insample ones(size(X_last_insample, 1))]), df_train_valid[max(1, end-tw+1):end, :date])
        end

        println("$run_name model done\n")

    end

    if get(config, :run, true) 
        out_dict = 

            Dict("coefs" => coefs, 
                "in-sample predictions" => insample_res)
        if !(n == end_train)
            out_dict["out-of-sample predictions"] = results
        end
        if size(X_pred, 1) != 0
            out_dict["last predictions"] = last_preds
        end
        if isempty(last_insample)
            out_dict["last insample"] = last_insample
        end

        store_coefs_results(out_dict,
                     df_train_valid, config[:final_output], insample_indices, oosample_indices; target_name=get(config, :target, "BQ"), additional_path_str= string(i-1))
    end
end


function run_train_test(model_fn::Function, df::DataFrame, 
    X::Array, y::Vector, params::Dict, target_name::String, step::Int, train_window::Int, end_train::Int, adap_update=1.0)
    """
    For each step:
    - Training Model Function for one split of data
    - Predict until the next step
    """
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
        # println("Steps: ", length(steps))
        # println("INSAMPLE: ", n_insample, "TRAIN WINDOW: ", train_window, "STEP LEN:", size(steps))
        
        # Assumption: if step < train_window, then enough to represent the data
        tot_n_insample = n_insample*(length(steps)-2) + min(end_train, n_insample) # Consider that the first iteration is not necessarily a full training window
        # println("Total Insample: ", tot_n_insample)

        insample_results = Vector{Float64}(undef, tot_n_insample)
        insample_dates = Vector{DateTime}(undef, tot_n_insample)
    
    end
    # println("INSAMPLE RESULTS", size(insample_results), size(insample_dates))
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
    # println("Results: ", size(results))
    
    insample_results = format_results(insample_results, insample_dates)
    # println("Insample: ", size(insample_results))
    
    # cols = copy(base_models)
    cols = get_coef_cols(df, target_name)

    coefs = DataFrame(coefs, cols)
    coefs.date = coef_dates
    # println("Coefs: ", size(coefs))
    # coefs[:, :date] = coef_dates
    @assert sum([count(ismissing,col) for col in eachcol(coefs)]) == 0
    @assert sum([count(ismissing,col) for col in eachcol(insample_results)]) == 0
    @assert sum([count(ismissing,col) for col in eachcol(results)]) == 0
    # println(length(insample_indices), " ", length(oosample_indices))
    # println(size(insample_results), " ", size(results))
    @assert length(insample_indices) == size(insample_results, 1)
    @assert length(oosample_indices) == size(results, 1)

    println("------------------------------\n------------------------------\nResults: ", first(results, 5))
    return insample_results, results, coefs, insample_indices, oosample_indices
end

function format_results(results::Vector{Float64}, dates::Vector{DateTime})
    return DataFrame(date=dates, prediction=results)
end

function tune_model(model_name::String, params::Dict, X::Array, y::Vector)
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
function store_df(df::DataFrame, dir_path::String, file_name::String)
    mkpath(dir_path)
    write(joinpath(dir_path, "$(file_name).csv"), df)
    println("Dataframe saved to $(dir_path)$(file_name).csv")
end

function get_coef_cols(df::DataFrame, target_name::String)
    cols = filter(c -> c != target_name && c != "date", names(df))
    push!(cols, "intercept")
    return cols
end

function store_coefs_results(storing::Dict{String, Dict{Symbol, DataFrame}}, df::DataFrame, path::String, insample_indices::Vector, oosample_indices::Vector; target_name::String="BQ", additional_path_str::String="")
    cols = get_coef_cols(df, target_name)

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
    println("Storing coefs...")
    for model_name in keys(storing["coefs"])
        for (name, (folder_path, val_dict)) in to_store
            # println("Storing: ", name, " for model: ", model_name)
            if !haskey(val_dict, model_name)
                println("Skipping: ", model_name)
                continue
            end
            curr_res = val_dict[model_name]
            write(joinpath(folder_path, "$(additional_path_str)_$(model_name).csv"), curr_res)

            if name == "out-of-sample predictions" || name == "in-sample predictions" || name == "last insample"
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
    
    println("Predictions stored to $(path)")
    for (name, errors_combined) in errors
        errors_summaries_list = errors_summary[name]
        # println("Errors: ", errors_summaries_list)
        curr_err_summ = vcat(errors_summaries_list...)
        # curr_err = vcat(errors_combined...)
        
        println("Errors for $(name): ")
        println(curr_err_summ[!, [:Model, :abs_error_max, :ap_error_mean, :ap_error_std]])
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
    @info "Starting Julia Run..."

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
        "--output_path", "-o"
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

    # println(ARGS)
    config_file = ARGS["config_file"]
    @info "Config File: $config_file"
    config = load_config(config_file)
    # update_config(config; ARGS)

    # df = get_data(config; ARGS["data_file"])
    println("-------------------------------Processing Data....-----------------------------")

    df, config = load_data_and_update_config(config; args=ARGS)

    # df, config = load_data_and_config(config_file, data_file, out_dir, name, train_ratio, train_window, adap_update, split_day, step)

    # out_fp = config[:final_output]

    # println("-------------------------------Output directory: $out_fp-----------------------------")
    dfs = get_data_splits(df, config)
    println("-------------------------------Running Models....-----------------------------")

    println("-------------------------------Configurations-----------------------------")
    for (k, v) in config
        if k == :julia_models
            println("Models: ")
            for model in v
                println(model)
            end
            continue
        elseif k == :python_models
            continue
        end
        println("$k: $v")
    end
    println("--------------------------------------------------------------------------------")

    for (i, df) in enumerate(dfs)
        run_models(i, df, config)
    end
    println("--------------------------------------------------------------------------------")
    println("------------------------------- Finished Julia Run -----------------------------")
    println("--------------------------------------------------------------------------------")


end

main()