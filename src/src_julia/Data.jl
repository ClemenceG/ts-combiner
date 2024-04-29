module DataPreprocessing
using DataFrames, CSV, Dates
export prep_data, synthetic_processing!, split_train_test, split_target

function prep_data(filename::String)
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
    df = _drop_cols(raw_df)
#     df = select(df, Not([:y])) #################################### DROPPING Y
    

    println(first(df, 5))
    println(last(df, 5))

    # Split target vs features
    # target_column = :BQ
    # df_X = select(df, Not([target_column]))
    # y = df[!, target_column]
        # # Extract features for calculations
    # X = Array{Float64, 2}(select(df_X, Not([:date])))

    println(first(df, 5))
    println(last(df, 5))


    println("Column Names :", names(df))
    start_datetime = df[1, :date]
    end_datetime = last(df[!, :date])
    println("Start Date: ", (start_datetime))
    println("End Date: ", end_datetime)
    println(size(df)[1]/24)
    return df
end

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
function _drop_cols(raw_df)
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
    println("No cols dropped")
    return raw_df
end


function synthetic_processing!(df_X::DataFrame; transform::String) #  residuals::Bool = false, correl::Bool = false
    #=
    To complete: correlated is hard coded currently done in notebook:synthetic_data.ipynb
    =#
    if cmp(transform, "residuals")
        df_X = select(df_X, Not([:date])) .- df[!, target_column]
        y = zeros(size(df, 1))
        print("#### Data Converted to Residuals ####")
    else  
        y = df[!, target_column]
    end
    
    
    if cmp(transform, "correlated")
        df_X[!,:M1] = df_X[!,:M2]
        df = select(df, [:M1, :M2, target_column, :date])
    end
    return 
end



function split_train_test(df::DataFrame, train_ratio::Float64; store::Bool=false, fp::String="")
    N, _ = size(df)
    train_days = N * train_ratio / 24.0
    train_size = Int(trunc(train_days * 24))  # Rounds down ?

    train = df[1:train_size, :]
    test = df[train_size+1:end, :]

    log = "Train size: \t$(size(train)) \nTest size: \t$(size(test))\n"

    if store
        mkpath(fp)
        train_fn = fp * "/train_data.csv"
        test_fn = fp * "/test_data.csv"

        CSV.write(train_fn, train)
        CSV.write(test_fn, test)
        log *= "Train data saved to $train_fn\nTest data saved to $test_fn\n"
    end

    log *= "-------------------------\n" ^ 3
    println(log)

    return Dict("train" => train, "test" => test)
end

function split_target(df::DataFrame, target::String="BQ")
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

end

