module DataUtils

import Dates: DateTime, hour
using DataFrames
import CSV: read
import YAML

export load_data_and_update_config, extract_df_from_csv, split_target, get_data_splits
export load_config, load_data, update_config, clean_df_for_analysis



function _time_parser(date::String)
    for fmt in ["yyyymmddHHMM", "yyyy-mm-dd HH:MM:SS", 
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

function _time_parser(date)
    for fmt in ["yyyymmddHHMM", "yyyy-mm-dd HH:MM:SS", 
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

function _drop_cols(raw_df::DataFrame, addi_cols_to_drop::Vector{Symbol})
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
    # println("No cols dropped")
    return raw_df
end
function clean_df_for_analysis(raw_df::DataFrame; residuals::Bool = false, correl::Bool = false)
    select!(raw_df, [k for (k,v) in pairs(eachcol(raw_df)) if !all(ismissing, v)])
    
    dropmissing!(raw_df)
    println(last(raw_df, 5))
    
    
    if typeof(raw_df[:, :date]) == Vector{Int}
        println("Converting Date to String")
        raw_df[!, :date] = string.(raw_df[!, :date])
    else
        println("Date is already in String format")
    end
    
    # print(typeof(raw_df[:, :date]))
    
    if typeof(raw_df[:, :date]) != Vector{DateTime}
        raw_df[!,:date]= _time_parser.(raw_df[!,:date])
    end

    target_column = :BQ
    df = _drop_cols(raw_df, Vector{Symbol}())
#     df = select(df, Not([:y])) #################################### DROPPING Y
    
    if correl
        df[!,:M1] = df[!,:M2]
        df = select(df, [:M1, :M2, target_column, :date])
    end
    println(first(df, 5))
    println(last(df, 5))
    df_X = select(df, Not([target_column]))

    if residuals
        df_X = select(df_X, Not([:date])) .- df[!, target_column]
        y = zeros(size(df, 1))
        print("#### Data Converted to Residuals ####")
    else  
        y = df[!, target_column]
    end
    println(first(df_X, 5))
    println(last(df_X, 5))
    dates = df[!, :date]
    X = Array{Float64, 2}(select(df_X, Not([:date])))
    println("Column Names :", names(df_X))
    start_datetime = df[1, :date]
    end_datetime = last(df[!, :date])
    println("Start Date: ", (start_datetime))
    println("End Date: ", end_datetime)
    println(size(dates)[1]/24)
    return dates, df_X, X, y
end


function extract_df_from_csv(filename::String, target::String; drop_cols::Vector{Symbol}=[])
    
    # Open CSV
    raw_df = read(filename, DataFrame)

    # Column direction cleaning
    raw_df = _drop_cols(raw_df, drop_cols)

    # Drop rows with missing values
    select!(raw_df, [k for (k,v) in pairs(eachcol(raw_df)) if !all(ismissing, v)])
    models = setdiff(names(raw_df), [target])
    dropmissing!(raw_df, models)
    # Convert :date col to datetime  
    if typeof(raw_df[:, :date]) == Vector{Int}
        println("Converting date to string")
        raw_df[!, :date] = string.(raw_df[!, :date])
    end
    
    if typeof(raw_df[:, :date]) != Vector{DateTime}
        raw_df[!,:date]= _time_parser.(raw_df[!,:date])
    end


    println(first(raw_df, 5))
    println(last(raw_df, 5))
    
    println("Column Names :", names(raw_df))
    start_datetime = raw_df[1, :date]
    end_datetime = last(raw_df[!, :date])
    day_cnt = size(raw_df)[1]/24
    println("For $filename")
    println("Start Date: $start_datetime \nEnd Date: $end_datetime \nTotal Days: $day_cnt\n")
    return raw_df
end


# function prep_data(file_path::String, drop_cols::Vector{Symbol})
#     df = CSV.read(file_path, DataFrame)
#     return select!(df, Not(drop_cols))
# end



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

function load_config(config_file::String)
    return YAML.load_file(config_file; dicttype=Dict{Symbol, Any})
end 


function read_config(config_file::String)
    config = YAML.load_file(config_file; dicttype=Dict{Symbol, Any})

    return config
end

function load_data(config::Dict; data_file::String="")
    drop_cols = haskey(config, :drop_columns) ? push!(config[:drop_columns], "Unnamed: 6") : ["Unnamed: 6"]

    config[:data][:train_file] = data_file == "" ? config[:data][:train_file] : data_file
    train_file = config[:data][:train_file]
    println("Training data ", train_file)

    if haskey(config[:data], :test_file) && data_file == ""
        test_file = config[:data][:test_file]
        data_dict = Dict(
            :train => extract_df_from_csv(train_file, config[:target], drop_cols=Symbol.(drop_cols)),
            :test => extract_df_from_csv(test_file, config[:target], drop_cols=Symbol.(drop_cols))
        )
        df = vcat(data_dict[:train], data_dict[:test])
        config[:end_train_date] = last(data_dict[:train][!, :date])
        config[:end_train_idx] = size(data_dict[:train])[1]
        config[:train_ratio] = Int(config[:end_train_idx])
        println("Using Test File: ", config[:data][:test_file])
    elseif haskey(config, :train_ratio)
        # println("Train ratio provided", config[:train_ratio])
        df = extract_df_from_csv(train_file, config[:target], drop_cols=Symbol.(drop_cols))
        train_ratio = config[:train_ratio]
        @assert 0 < train_ratio <= 1
        config[:train_ratio] = train_ratio

    else
        df = extract_df_from_csv(train_file, config[:target], drop_cols=Symbol.(drop_cols))
        println("Train ratio not provided, using default 80%")
        config[:train_ratio] = 0.8
    end
    println("Train ratio: ", config[:train_ratio])
    
    return df
end



function load_data_and_update_config(config::Dict{Symbol, Any}; args::Dict{String, Any})

    # Verify config file provided and check if data file is provided
    # Read Config file
    if haskey(args, "data_file") && args["data_file"] != ""
        # @info "Data file provided: $data_file\n"
        # @info "Config file provided: $config_file\n"
        # config = read_config(config_file)  
        config[:data][:train_file] = args["data_file"]
    elseif isempty(config_file)
        println("Specify accessible data file")
        error("Configuration file not found")
    end

    type_dict = Dict(
        "output_path" => String,
        "name" => String,
        "train_ratio" => Float64,
        "train_window" => Int,
        "adap_update" => Float64,
        "split_day" => Int,
        "step" => Int
    )
    # Update Config Dict with Command Line arguments
    for (key, val) in args
        if val != "" && !isnothing(val) && haskey(type_dict, key)
            cur_type = type_dict[key]
            if key == "split_day" && val == "peak"
                config[Symbol(key)] = val
            elseif key == "name" && val != "" && length(val) > 4 && val[end-3:end] == ".csv"
                config[Symbol(key)] = val[1:end-4]
            elseif val isa cur_type
                config[Symbol(key)] = val
            else
                config[Symbol(key)] = parse(cur_type, val)
            end
        end
    end
    # config[:train_ratio] = train_ratio == "" ? config[:train_ratio] : parse(Float64, train_ratio)

    # Load Data
    config[:target] = haskey(config, :target) ?  config[:target] : "BQ" 
    df = load_data(config; data_file=config[:data][:train_file])

    
    config[:split_str] = string(config[:train_ratio])
    if config[:julia_models] === nothing || length(config[:julia_models]) == 0
        error("No models specified in config")
    end

    split_str = "$(config[:train_ratio])" 
    config[:final_output] =  joinpath(config[:output_path], "$(config[:name])_$(split_str)_$(config[:train_window])_$(config[:step])_$(config[:split_day])/")

    return df, config
end


function get_data_splits(df::DataFrame, config::Dict)
    if haskey(config, :split_day)
        split_day = config[:split_day]

        if split_day isa Int && split_day > 0
            println("Splitting data into $split_day groups")
            group_hr = div.(hour.(df[!, :date]), split_day)
            dfs = [df[group_hr .== i, :] for i in 0:div(24, split_day)-1]
        elseif split_day == "peak"
            println("Splitting data into peak hours")
            peaks = [[6, 7, 8, 9], [10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], [22, 23, 0, 1, 2, 3, 4, 5]]
            index = hour.(df[!, :date])
            println(size(index))
            # println(indexin(index, peak))
            # for peak in peaks
            #     println("Peak hours: ", peak)
            #     println("Index: ", indexin(index, peak))
            # end

            dfs = [df[in.(index, Ref(peak)), :] for peak in peaks]
            # dfs = [df[index .∈ peak, :] for peak in peaks]
            for d in dfs
                println("Unique hours in each group: ", size(d))
            end
        else
            println("Splitting data into one group")
            dfs = [df]
        end
        # println("Unique hours in each group: ", [unique(hour.(df[!, :date])) for df in dfs])
    else
        dfs = [df]
    end
    return dfs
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
