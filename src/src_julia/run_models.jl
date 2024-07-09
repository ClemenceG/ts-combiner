include("./data.jl")
# include("./Utils.jl")
include("./models.jl")
include("./data_utils.jl")
using Dates
using DataFrames
using CSV
using Logging
using .DataUtils
using .MyModels


# const models = Dict(
#     :backslash => backslash,
#     # :backslash_intercept => backslash_intercept,
#     :inverse => inverse,
#     :glm => glm,
#     :pseudo_inverse => pseudo_inverse,
#     :cholesky_decomposition => cholesky_decomposition,
#     :qr_decomposition => qr_decomposition,
#     :linear_constrained => linear_constrained
# )
    


function load_data_and_config(config_file::String, data_file::String="")
    if !isempty(data_file)
        @info "Data file provided: $data_file\n"
        @info "Config file provided: $config_file\n"
        config = read_config(config_file)     
        # if endswith(data_file, ".csv")
        #     out_fp = data_file[1:end-4]
        # end        
        config[:data][:train_file] = data_file
    elseif isempty(config_file)
        println("Specify accessible data file")
        error("Configuration file not found")
    else
        @info "Config file provided: $config_file\n"
        config = read_config(config_file)
    end


    # if !isempty(out_fp)
    #     config[:output_path] = out_fp
    # end

    drop_cols = haskey(config, :drop_columns) ? push!(config[:drop_columns], "Unnamed: 6") : ["Unnamed: 6"]
    println(drop_cols)

    train_file = config[:data][:train_file]
    println(train_file)

    if haskey(config[:data], :test_file)
        test_file = config[:data][:test_file]
        data_dict = Dict(
            :train => extract_df_from_csv(train_file, drop_cols=Symbol.(drop_cols)),
            :test => extract_df_from_csv(test_file, drop_cols=Symbol.(drop_cols))
        )
        df = vcat(data_dict[:train], data_dict[:test])
        train_ratio = size(data_dict[:train], 1) / size(df, 1)
    elseif haskey(config, :train_ratio)
        println()
        df = extract_df_from_csv(train_file, drop_cols=Symbol.(drop_cols))
        train_ratio = config[:train_ratio]
    else
        df = extract_df_from_csv(train_file, drop_cols=Symbol.(drop_cols))
        train_ratio = 0.8
    end
    
    return df, config, train_ratio
end

function get_data_splits(df::DataFrame, config::Dict)
    if haskey(config, :split_day)
        split_day = config[:split_day]

        if split_day isa Int && split_day > 0
            println("Splitting data into $split_day groups")
            group_hr = div.(Dates.hour.(df[!, :date]), split_day)
            dfs = [df[group_hr .== i, :] for i in 0:div(24, split_day)-1]
        elseif split_day == "peak"
            println("Splitting data into peak hours")
            peaks = [[6, 7, 8, 9], [10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], [22, 23, 0, 1, 2, 3, 4, 5]]
            dfs = [df[hour.(df[!, :date]) .∈ peak, :] for peak in peaks]
        else
            println("Invalid split day, Splitting data into one group")
            dfs = [df]
        end
        println("Unique hours in each group: ", [unique(hour.(df[!, :date])) for df in dfs])
    else
        dfs = [df]
    end
    return dfs
end

function run_train_test(model_fn, df, X, y, params, step, train_window, end_train)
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

        coefs[i, :] = curr_coefs
        # coefs[i, end] = mean(y_train)  # Example intercept handling
        coef_dates[i] = df.date[cntr]
        
        pred_indices = cntr+1:min(cntr+step, n)
        X_test = [X[pred_indices, :] ones(size(pred_indices, 1))]
        preds = predict(curr_coefs, X_test)
        results[pred_indices .- end_train] .= preds
    end

    return results, coefs, coef_dates
end

function store_coefs_results(coefs, results, config, coef_dates, results_dates, df, i)

    cols = filter(c -> c != get(config, :target, "BQ") && c != "date", names(df))
    push!(cols, "intercept")
    
    split_str = haskey(config[:data], :test_file) ? "$(config[:data][:test_file])" : "$(config[:train_ratio])"
    path = joinpath(config[:output_path], "$(config[:name])_$(split_str)_$(config[:train_window])_$(config[:step])_$(config[:split_day])/")
    isdir(path) || mkdir(path)
    println("------------------------------\n------------------------------\nColumns: ", cols)
    for (model_name, model_coefs) in coefs
        coefs_df = DataFrame(model_coefs, cols)
        coefs_df[:, :date] = coef_dates
        CSV.write(joinpath(path, "$(i-1)_$(model_name)_coefs.csv"), coefs_df)
        println("------------------------------\nCoefs stored for: ", model_name, size(coefs_df))
        println(first(coefs_df, 5))
        println("$(model_name) coefs saved to $(path)/$(i-1)_$(model_name)_coefs.csv")
    end

    res_df = DataFrame(results)
    res_df = hcat(last(df, size(res_df, 1)), res_df)
    @show first(res_df, 5)
    CSV.write(joinpath(path, "$(i-1)_julia_results.csv"), res_df)
    @info "Results saved to $(path)/$(i-1)_julia_results.csv"
    return
end


function get_model_attrbs(name, X, y, config)
    if typeof(name) <: String
        run_name = Symbol(name)
        model_name = Symbol(name)
        params = Dict()
    elseif typeof(name) <: Dict
        run_name = collect(keys(name))[1]
        model_name = Symbol(name[run_name][:name])
        params = name[run_name][:params]
    else
        error("Model name must be a string or dict")
    end

    # if get(config, :tune, false)
    #     params = tune_model(model_name, params, X, y) # best params
    # end
    println("Running model: $model_name")

    model_fn = get_model(model_name)

    return run_name, model_fn, params
    
end

function run_models(i, df, config, train_ratio)
    target = get(config, :target, "BQ")
    X, y = split_target(df, target)
    n = size(X, 1)
    

    end_train = Int(floor(n * train_ratio))
    println("Running for $n rows\nEnd train: $end_train")

    step = config[:step] <= 0 ? n - end_train + 1 : config[:step]
    train_window = config[:train_window] <= 0 ? n : config[:train_window]

    

    coefs = Dict{Symbol, Matrix{Float64}}()
    results = Dict{Symbol, Vector{Float64}}()
    coef_dates = Vector{DateTime}()

    for name in config[:models]
        println("Running model: $name")
        run_name, model_fn, params = get_model_attrbs(name, X, y, config)
        if get(config, :run, true)
            results[run_name], coefs[run_name], coef_dates = run_train_test(model_fn, df, X, y, params, step, train_window, end_train)
            println("$name model done")
        end
    end
    results_dates = df[end_train+1:end, :date]

    if get(config, :run, true) 
        store_coefs_results(coefs, results, config, coef_dates, results_dates, df, i)
    end
end

function tune_model(model_name, params, X, y)
    tune_fn = get_tune_fn(model_name)
    best_params = tune_fn(X, y, params)
    return best_params
end



function main()
    if length(ARGS) < 3
        @error "Incorrect number of arguments"
        exit(1)
    end

    config_file, data_file, train_ratio = ARGS[1], ARGS[2], ARGS[3]
    df, config, train_ratio_config = load_data_and_config(config_file, data_file)
    train_ratio = train_ratio == "" ? train_ratio_config : parse(Float64, train_ratio)
    dfs = get_data_splits(df, config)

    for (i, df) in enumerate(dfs)
        run_models(i, df, config, train_ratio)
    end


end

main()