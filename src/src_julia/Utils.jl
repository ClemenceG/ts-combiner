####################### Metrics #######################
module Metrics
function mean_absolute_percentage_error(y_true::Vector{Float64}, y_pred::Vector{Float64})
    abs_errors = abs.(y_true .- y_pred)
    percentage_errors = abs_errors ./ y_true
    return mean(percentage_errors)
end

# MSE (Mean Squared Error)
function mean_squared_error(y_true::Vector{Float64}, y_pred::Vector{Float64})
    squared_errors = (y_true .- y_pred) .^ 2
    return mean(squared_errors)
end

function neg_mean_squared_error(y_true::Vector{Float64}, y_pred::Vector{Float64})
    return - mean_squared_error(y_true, y_pred)
end

function neg_mean_absolute_error(y_true::Vector{Float64}, y_pred::Vector{Float64})
    abs_errors = abs.(y_true .- y_pred)
    return -mean(abs_errors)
end
end

#######################  #######################

module Utils
export read_config

import YAML

function read_config(config_file::String)
    config = nothing
    # open(config_file, "r") do file
    #     config = YAML.load(file,  dicttype=Dict{Symbol,Any})
    # end
    config = YAML.load_file(config_file; dicttype=Dict{Symbol, Any})

    return config
end

end