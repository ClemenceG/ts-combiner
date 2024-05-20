    

baseDir = @__DIR__
@info "Starting in $baseDir"

# include("./Experiment.jl")
# using .SingleExperiment
include("./Data.jl")
include("./Utils.jl")
include("./MyModels.jl")
using .MyModels
using .Utils
using .DataPreprocessing
using DataFrames, CSV
using Dates
# using ScikitLearn
# @sk_import linear_model: LinearRegression, Lasso, Ridge

function run_models(i, df, config, train_ratio)
    ################## Extract Array and Target ##################
    X, y = split_target(df)
    @assert 0 <= train_ratio <= 1 "Train Ratio must be between 0 and 1"
    @info "Splitting $(data_file) into train/test data with train ratio $(train_ratio)"

    models = [Symbol(model) for model in config[:models]]
    if config[:step] == 0
        step = end_train
        train_window = end_train-1
    else
        step = config[:step]
        train_window = config[:train_window]
    end
    @show tot_iters = div(size(X,1)-end_train, step)
    @show tot_preds = size(X,1)-end_train
    coefs = Dict(k => Array{Float64}(undef, tot_iters+1,  size(X, 2)) for k in models)
    coef_dates = Vector{Dates.DateTime}(undef, tot_iters+1)
    results = Dict(k => Vector{Float64}() for k in models)
    @info "Training Models: starting at $(end_train) out of $(size(X, 1))"
    for model_name in config[:models]
        model_name = Symbol(model_name)
        model_fn = model_functions[model_name]
        cntr = end_train-1

        println("Model: ", model_name)
        
        while cntr < size(X, 1)
            if div(div(cntr-end_train, step), 10)== 0
                println("Iteration: ", div(cntr-end_train, step))
            end
            # @show typeof(coefs[model_name][1])
            curr_coefs = model_fn(X[cntr-train_window:cntr, :], y[cntr-train_window:cntr])
            coef_idx = div(cntr-end_train,step)+1
            coefs[model_name][coef_idx, :] .=  curr_coefs
            coef_dates[coef_idx] = df.date[cntr]
            
            pred_cntr = if cntr + step > size(X, 1)
                size(X, 1)
            else 
                cntr + step
            end

            if !isfinite(sum(curr_coefs))
                print("Model: ", model_name, " is not finite at iteration: ", cntr)
                print("Curr_coefs: ", curr_coefs)
                curr_preds = Vector{Float64}(undef, pred_cntr-cntr+1)
            else
                curr_preds = predict(curr_coefs, X[cntr-1:pred_cntr, :])
            end
            print("Curr_preds: ", pred_cntr-cntr)
            println("Curr_preds: ", size(X[cntr:pred_cntr, :]))
            println("Curr_preds: ", size(curr_preds))
            append!(results[model_name], curr_preds)
            cntr += step
        end

        @show size(results[model_name])
        @show size(coefs[model_name])

    end
    res_df = DataFrame(results)
    println("Res DF size", size(res_df))
    println("Models size", size(df[end_train:size(X,1), :]))
    res_df = hcat(res_df, df[end_train:size(X,1), :]; makeunique=true)

    coefs_df = Dict(
        model_name => DataFrame(coefs[model_name], :auto) for model_name in keys(coefs)
    )
    @show size(coef_dates)
    for (k, v) in coefs_df
        @show size(v)
        v[!, :date] .= coef_dates
    end
    @show first(res_df,5)
    @show coefs_df


    # Store Results and Coefficients
    path = config[:output_path]*config[:name]*"_"*string(config[:step])*"_"*string(config[:train_window])*"_"*string(config[:split_day])*"/"
    if isdir(path) == 0
        mkdir(path)
    end
    for (k, v) in coefs_df
        CSV.write(path*string(i-1)*"_"*string(k)*"_coefs.csv", v)
        println("Writing Coefs for ", k, " to ", path*string(i-1)*"_"*string(k)*"_coefs.csv")
    end

    CSV.write(path*string(i-1)*"_julia_results.csv", res_df)
    println("Writing Results to ", path*string(i-1)*"julia_results.csv")
end

const model_functions = Dict(
#     ## OLS Models
    :backslash => (X, y) -> backslash(X, y),
    :inverse => (X, y) ->inverse(X, y),
    :glm => (X, y) -> glm(X, y),
#     # :pseudo_inverse => (X, y) -> pinv(X' * X) * (X' * y),
    :pseudo_inverse => (X, y) -> pseudo_inverse(X, y),
    :cholesky_decomposition =>(X, y) -> cholesky_decomposition(X, y),
    :qr_decomposition => (X, y) -> qr_decomposition(X, y),
    :linear_constrained => (X, y) -> linear_constrained(X, y),
)



#### Get Arguments ####
if length(ARGS) == 3
    config_file = ARGS[1]
    data_file = ARGS[2]
    train_ratio = ARGS[3]
    
    # Get config file
    config = read_config(config_file)

    # Get and clean data from CSV
    # Store cleaned data in a new file
    if isfile(data_file)
        @info "Training Model using config file and data from $(data_file)"
        df = prep_data(data_file)
        out_fp = data_file[1:end-4] * "_cleaned.csv"
        if isempty(train_ratio)
            @info "Using config train ratio"
            train_ratio =config[:train_ratio]
        end
        train_ratio = parse(Float64, train_ratio)
    elseif isfile(config[:data][:train_file])
        @info "Training Model using config file : $(config_file)"

        @info "Training Model using config file and data from config file: $(config_file)"

        
        out_fp = config[:data][:train_file][1:end-4] * "_cleaned.csv"
        if haskey(config[:data], :test_file)
            test_df = prep_data(config[:data][:test_file])
            out_fp = config[:data][:train_data][1:end-4] * "_cleaned.csv"
            # CSV.write(out_fp, hstack(df, test_df))
            data_dict = Dict(:train => prep_data(train_file), :test => prep_data(test_file))
            end_train = size(data_dict[:train], 1)
            df = hstack(data_dict[:train], data_dict[:test])
            train_ratio = size(data_dict[:train], 1) /size(df, 1)
        elseif isempty(train_ratio) && haskey(config, :train_ratio)
            df = prep_data(config[:data][:train_file])
            train_ratio = config[:train_ratio]
            # train_ratio = parse(Float64, config[:train_ratio])
        else
            @error "Train Ratio not provided"
            exit()
        end
    else
        @error "Data file not found"
        exit()
    end

    ### Get Config Params
    if haskey(config, :split_day) && config[:split_day] > 0
        split_day = config[:split_day]
        @info "Splitting $(data_file) into train/test data at day $(split_day)"
        end_train = split_day * 24
        group_hr  = div.(Dates.Hour.(df[!, :date]), split_day)
        # dfs = [df[group_hr == i] for i in range(int(24/int(config['split_day'])))]
        dfs = [df[(group_hr .== Hour(i)), :] for i in 0:div(24, split_day)-1]
    else
        dfs = [df]
        # step = 0
    end

    @show size(dfs)
    ##### Split Data into Train and Test #####
    # println("Train Ratio: ", typeof(train_ratio))
    # println("Size of dfs: ", typeof(size(dfs[1], 1)))
    train_days = size(dfs[1], 1) * train_ratio / 24.0
    end_train = Int(trunc(train_days * 24))+1

    for (idx, df) in enumerate(dfs)
        run_models(idx, df, config, train_ratio)
    end

@show config


else
    @error "Incorrect number of arguments"
    exit()
end