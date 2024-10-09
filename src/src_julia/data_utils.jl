module DataUtils

import Dates: DateTime, hour
using DataFrames
import CSV: read
import YAML

export load_data_and_config, extract_df_from_csv, split_target, get_data_splits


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
    # println("No cols dropped")
    return raw_df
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

function read_config(config_file::String)
    config = nothing
    # open(config_file, "r") do file
    #     config = YAML.load(file,  dicttype=Dict{Symbol,Any})
    # end
    config = YAML.load_file(config_file; dicttype=Dict{Symbol, Any})

    return config
end

function load_data(config::Dict, data_file::String)

    
    drop_cols = haskey(config, :drop_columns) ? push!(config[:drop_columns], "Unnamed: 6") : ["Unnamed: 6"]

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

# func convert_type(val::String, type::Type)
#     try
#         return parse(type, val)
#     catch
#         return val
#     end
# end


function load_data_and_config(config_file::String; data_file::String="", out_dir::String="", name::String="",  train_ratio::String="", train_window::String="", adap_update::String="", split_day::String="", step::String="")

    # Verify config file provided and check if data file is provided
    # Read Config file
    if !isempty(data_file)
        @info "Data file provided: $data_file\n"
        @info "Config file provided: $config_file\n"
        config = read_config(config_file)  
        config[:data][:train_file] = data_file
    elseif isempty(config_file)
        println("Specify accessible data file")
        error("Configuration file not found")
    else
        @info "Config file provided: $config_file\n"
        config = read_config(config_file)
    end

    input_vars = Dict(
        :out_dir => (String, out_dir),
        :name => (String, name),
        :train_ratio => (Float64, train_ratio),
        :train_window => (Int, train_window),
        :adap_update => (Float64, adap_update),
        :split_day => (Int, split_day),
        :step => (Int, step)
    )
    # Update Config Dict with Command Line arguments
    for (key, (cur_type, val)) in input_vars
        if val != "" && !isnothing(val)
            if key == :split_day && val == "peak"
                config[key] = val
            elseif key == :name && val != "" && length(val) > 4 && val[end-4:end] == ".csv"
                config[key] = val[1:end-4]
            elseif val isa cur_type
                config[key] = val
            else
                config[key] = parse(cur_type, val)
            end
        end
    end
    # config[:train_ratio] = train_ratio == "" ? config[:train_ratio] : parse(Float64, train_ratio)

    # Load Data
    config[:target] = haskey(config, :target) ?  config[:target] : "BQ" 
    df = load_data(config, data_file)

    # config[:output_path] =out_dir == "" ? config[:output_path] : out_dir
    # if name != "" && length(name) > 4 && name[end-4:end] == ".csv"
    #     name = name[1:end-4]
    #     println("Firstt Name: ", name)
    # else
    #     name = name
    #     println("Second Name: ", name)
    # end
    # if name != ""
    #     config[:name] = name
    #     println("No name provided")
    # end
    # # name = name != "" && length(name) > 4 && name[end-4:end] == ".csv" ? name[1:end-4] : name
    # config[:name] = name == ""  ? config[:name] : name
    # config[:train_window] = train_window == "" ? config[:train_window] : parse(Int, train_window)
    # config[:step] = step == "" ? config[:step] : parse(Int, step)
    # if adap_update != ""
    #     config[:adap_update] = parse(Float64, adap_update)
    # end

    # if split_day == "peak"
    #     config[:split_day] = split_day
    # elseif split_day != ""
    #     config[:split_day] = parse(Int64, split_day)
    # end
    config[:split_str] = string(train_ratio)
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
