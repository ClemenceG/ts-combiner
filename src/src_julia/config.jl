module Config
export CombinationParameters
using DataFrames
import Dates: DateTime

struct CombinationParameters

    id::String
    base_predictions::DataFrame
    run::Bool
    train_ratio::Float64
    train_window::Int64
    step::Int64
    split_day::String
    models::Models
    output_dir::String
    final_output_dir::String
end

#### Initialize parameters
# One initializers with the parameters

# One initializers with the dictionary

#### Initialize Models; called by Initialize parameters


##### If dictionary, update parameter types



##### 

# struct Models
#     run_name::String
#     model_name::func
#     params::Dict{String, Any}
# end
# train_ratio: .2
# train_window: 168

# step: 24

# split_day: -1


# # "GLM with Gaussian Link" , "Minimum Norm Solution" , "Constrained Min SE (=1, >0)", "Constrained Min SE (>0)"

# julia_models:
# - GLM with Gaussian Link:
#     name: GLM with Gaussian Link
#     params:
#       fit_intercept: True
# - GLM with Gaussian Link Intercept:
#     name: GLM with Gaussian Link
#     params:
#       fit_intercept: False

# struct Predictions
#     date::Vector{DateTime}
#     predictions::Array{Float}
#     models::Vector{}

# end

# func prediction_from_df(df::DataFrame)






end