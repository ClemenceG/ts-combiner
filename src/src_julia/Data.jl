module DataPreprocessing
using DataFrames, CSV, Dates
export synthetic_processing!, split_train_test, split_target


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



end

