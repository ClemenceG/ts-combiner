    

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
# using ScikitLearn
# @sk_import linear_model: LinearRegression, Lasso, Ridge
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
        train_ratio = .8
    else
        train_ratio = parse(Float64, train_ratio)
        @assert 0 <= train_ratio <= 1 "Train Ratio must be between 0 and 1"
        @info "Splitting $(data_file) into train/test data with train ratio $(train_ratio)"
    end
    train_days = size(df, 1) * train_ratio / 24.0
    end_train = Int(trunc(train_days * 24))


elseif length(ARGS) == 1
    ###### Get Data FileName from Config File ######
    config_file = ARGS[1]
    @info "Training Model using config file and data from config file: $(config_file)"
    config = read_config(config_file)
    train_file = config["dataset"]["train_file"]
    test_file = config["dataset"]["test_file"]
    
    data_dict = Dict("train" => prep_data(train_file), "test" => prep_data(test_file))
    end_train = size(data_dict["train"], 1)
    df = hstack(data_dict["train"], data_dict["test"])
else
    @error "Specify accessible data file or config_file"
    exit()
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
    :lasso => (X, y) -> lasso(X, y),
)

@show config

################## Extract Array and Target ##################
X, y = split_target(df)
models = [Symbol(model) for model in config[:models]]
@show tot_iters = div(size(X,1)-end_train, config[:step])
@show tot_preds = size(X,1)-end_train
coefs = Dict(k => Array{Float64}(undef, tot_iters+1,  size(X, 2)) for k in models)
results = Dict(k => Vector{Float64}() for k in models)
@info "Training Models: starting at $(end_train) out of $(size(X, 1))"
for model_name in config[:models]
    model_name = Symbol(model_name)
    model_fn = model_functions[model_name]
    cntr = end_train

    println("Model: ", model_name)
    while cntr < size(X, 1)
        if mod(cntr, 1) == 0
            println("Iteration: ", cntr)
        end
        # @show typeof(coefs[model_name][1])
        curr_coefs = model_fn(X[cntr-config[:train_window]:cntr, :], y[cntr-config[:train_window]:cntr])
        coefs[model_name][div(cntr-end_train,config[:step])+1, :] .=  curr_coefs

        
        pred_cntr = if cntr + config[:step] > size(X, 1)
            size(X, 1)
        else 
            cntr + config[:step]
        end

        if !isfinite(sum(curr_coefs))
            print("Model: ", model_name, " is not finite at iteration: ", cntr)
            print("Curr_coefs: ", curr_coefs)
            curr_preds = Vector{Float64}(undef, pred_cntr-cntr+1)
        else
            curr_preds = predict(curr_coefs, X[cntr+1:pred_cntr, :])
        end
        append!(results[model_name], curr_preds)
        cntr += config[:step]
    end
    @show size(results[model_name])
    @show size(coefs[model_name])

end
@show coefs
@show results

coefs_df = Dict(
    model_name => DataFrame(coefs[model_name], :auto) for model_name in keys(coefs)
)
for (k, v) in coefs_df
    CSV.write(config[:output_path]*String(k)*"_coefs.csv", v)
end

res_df = DataFrame(results)
res_df = hcat(res_df, df[end_train+1:size(X,1), :]; makeunique=true)
@show first(res_df,5)
@show last(res_df,5)
@show coefs_df
CSV.write(config[:output_path]*config[:name]*".csv", res_df)
