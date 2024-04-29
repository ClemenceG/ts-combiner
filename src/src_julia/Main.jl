# function main()
# 

#     # Make sure that Experiment and its methods are defined somewhere in your Julia code.

#     experiment.get_data()
#     experiment.train()
#     experiment.evaluate()
# end

# # This block checks if this script is being run as a main script and not being included elsewhere
# if abspath(PROGRAM_FILE) == abspath(@__FILE__)
#     main()
# end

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

@show ARGS



# function main()
if length(ARGS) == 3
    config_file = ARGS[1]
    data_file = ARGS[2]
    train_ratio = ARGS[3]
    
    # Get config file
    @info "Training Model using config file : $(config_file)"
    config = read_config(config_file)

    # Get and clean data from CSV
    # Store cleaned data in a new file
    df= prep_data(data_file)
    out_fp = data_file[1:end-4] * "_cleaned.csv"

    ##### Split Data into Train and Test #####
    if isempty(train_ratio)
        @info "Train/Test ratio not provided, only cleaning"
        train_ratio = nothing
    else
        train_ratio = parse(Float64, train_ratio)
        @assert 0 <= train_ratio <= 1 "Train Ratio must be between 0 and 1"
        @info "Splitting $(data_file) into train/test data with train ratio $(train_ratio)"
    end
    data_dict = if !isnothing(train_ratio)
        @info "Splitting..."
        split_train_test(df, train_ratio; store=true, fp=out_fp)
    else
        @info "Storing clean data..."
        train_fn = "$(out_fp)_clean.csv"
        CSV.write(train_fn, df)
        @info "Clean data saved to: $(train_fn)"
        Dict("train" => df, "test" => nothing)
    end

elseif length(ARGS) == 1
    ###### Get Data FileName from Config File ######
    config_file = ARGS[1]
    @info "Training Model using config file and data from config file: $(config_file)"
    config = read_config(config_file)
    train_file = config["dataset"]["train_file"]
    test_file = config["dataset"]["test_file"]
    data_dict = Dict("train" => prep_data(train_file), "test" => prep_data(test_file))
else
    @error "Specify accessible data file or config_file"
    exit()
end

# cd(baseDir)
# push!(LOAD_PATH, pwd())
@show config

################## Extract Array and Target ##################
model_data_dict = Dict{String, Dict}()
for (k, v) in data_dict
    if isnothing(v)
        model_data_dict[k] = nothing
        continue
    end
    X, y = split_target(v)
    model_data_dict[k] = Dict("X" => X, "y" => y)
end


#################### Get and Train Models ######################
# @show getfield(Data, "split_target")(data_dict["train"])
experiments = Vector{Experiment}()
for fn in config[:model_config_files]
    model_config = read_config(fn)
    curr_exp = if :hyperparameters in keys(model_config[:model])
        getfield(MyModels, Symbol(model_config[:model][:name]))(model_data_dict["train"]["X"], model_data_dict["train"]["y"], model_config[:model][:hyperparameters])
    else
        getfield(MyModels, Symbol(model_config[:model][:name]))(model_data_dict["train"]["X"], model_data_dict["train"]["y"])
    end
    push!(experiments, curr_exp)
end

@show experiments



#################### Predict Test Set ######################
if @isdefined model_data_dict["test"]["X"]
    X_test = model_data_dict["test"]["X"]
    println("Predicting Test Results...") 
else
    X_test = X
end
y_hat_ols = evaluate(beta_hat_ols, X)
y_hat_highs = evaluate(beta_hat_highs, X)
res_df = DataFrame(BQ=y, ols=y_hat_ols, highs=y_hat_highs)
res_df = hcat(res_df, df_X_test)


coef_df = DataFrame(mod_names=mod_names, ols=beta_hat_ols, highs=beta_hat_highs)
@show first(res_df,5)
@show last(res_df,5)
@show coef_df



# /exp1 = Experiment(;d...)
# @show exp1
# for val in values(config)
#     println(typeof(val))
# end
# @show exp2 = Experiment(;config...)
# someType=SomeType(field1="aaa")
# runModel(someType)