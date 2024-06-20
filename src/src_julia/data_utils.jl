module DataUtils

using Dates
using DataFrames
using CSV
import YAML

export read_config, extract_df_from_csv, split_target


function _time_parser(date)
    for fmt in ["yyyy-mm-dd HH:MM:SS", "yyyymmddMMSS", 
                "yyyy-mm-dd HH:MM", "yyyy-mm-dd H:MM", ]
        try
            return DateTime(date, fmt)
        catch
            # Only continue to try other formats
            continue  
        end
    end
    println("Datetime str format off: ", date)
    return date # Or another appropriate default
end

function _drop_cols(raw_df, addi_cols_to_drop::Vector{Symbol})
    for cols_to_drop in [[:timestamp], [:Column26, :Column27, :residus_POND, :POND], 
            [:timestamp, :date, :Column7], 
            [:POND, :residus_POND]]
        try
            df = select(raw_df, Not(cols_to_drop))
            return df
        catch
            continue
        end
    end
    for col in addi_cols_to_drop
        try
            df = select(raw_df, Not(col))
            return df
        catch
            println("Column not found: ", col)
            continue
        end
    end
    println("No cols dropped")
    return raw_df
end



function extract_df_from_csv(filename::String; drop_cols::Vector{Symbol}=[])   
    # Open CSV
    raw_df = CSV.read(filename, DataFrame)

    # Drop rows with missing values
    select!(raw_df, [k for (k,v) in pairs(eachcol(raw_df)) if !all(ismissing, v)])
    
    dropmissing!(raw_df)
    println(last(raw_df, 5))
    
    # Convert :date col to datetime  
    if typeof(raw_df[:, :date]) == Int
        raw_df[!, :date] = string.(raw_df[!, :date])
    end
    
    print(typeof(raw_df[:, :date]))
    
    if typeof(raw_df[:, :date]) != Vector{DateTime}
        raw_df[!,:date]= _time_parser.(raw_df[!,:date])
    end

    # Column direction cleaning
    df = _drop_cols(raw_df, drop_cols)
#     df = select(df, Not([:y])) #################################### DROPPING Y
    

    # Split target vs features
    # target_column = :BQ
    # df_X = select(df, Not([target_column]))
    # y = df[!, target_column]
        # # Extract features for calculations
    # X = Array{Float64, 2}(select(df_X, Not([:date])))

    println(first(df, 5))
    # println(last(df, 5))


    println("Column Names :", names(df))
    start_datetime = df[1, :date]
    end_datetime = last(df[!, :date])
    day_cnt = size(df)[1]/24
    println("Start Date: $start_datetime \nEnd Date: $end_datetime \nTotal Days: $day_cnt\n")
    return df
end


function prep_data(file_path::String, drop_cols::Vector{Symbol})
    df = CSV.read(file_path, DataFrame)
    return select!(df, Not(drop_cols))
end

function split_target(df::DataFrame, target::String=:BQ)
    @assert !isnothing(df) "DataFrame is None."
    @assert target in names(df) "The column '$target' is not present in the DataFrame."

    # Features DataFrame

    X = select(df, Not(["date", target]))  # Select all columns except 'target'
    
    # If 'timestamp' column exists, drop it from X
    if :timestamp in names(X)
        select!(X, Not(:timestamp))  # Modify X in-place
    end

    # Target Series
    y = df[:, target]
    # Split target vs features)
    # y = df[!, target_column]
    # Extract features for calculations
    X = Array{Float64, 2}(X)

    # Assert to check if the number of rows in X and y are equal
    @assert size(X)[1] == size(y)[1] "Shape mismatch: X has $(size(X)[1]) columns, y has $(size(y)[1]) elements."

    return X, y
end

function read_config(config_file::String)
    config = nothing
    # open(config_file, "r") do file
    #     config = YAML.load(file,  dicttype=Dict{Symbol,Any})
    # end
    config = YAML.load_file(config_file; dicttype=Dict{Symbol, Any})

    return config
end

end # module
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
