module CalculateMetrics
using DataFrames
import Statistics: quantile, mean, std
export calculate_error, calculate_abs_error, calculate_sqr_error, calculate_above_threshold, calculate_abs_percent_error
export apply_metrics_to_df, summarize_metrics, apply_and_summarize_metrics

# Calculate error (difference between predicted and actual)
function calculate_error(actual::AbstractVector, predicted::AbstractVector)
    return predicted .- actual
end

# Calculate absolute error
function calculate_abs_error(actual::AbstractVector, predicted::AbstractVector)
    return abs.(calculate_error(actual, predicted))
end

# Calculate squared error
function calculate_sqr_error(actual::AbstractVector, predicted::AbstractVector)
    return calculate_abs_error(actual, predicted) .^ 2
end

# Calculate whether the absolute error is above a certain threshold
function calculate_above_threshold(actual::AbstractVector, predicted::AbstractVector, threshold::Real)
    return calculate_abs_error(actual, predicted) .> threshold
end

# Calculate absolute percent error
function calculate_abs_percent_error(actual::AbstractVector, predicted::AbstractVector)
    return calculate_abs_error(actual, predicted) ./ actual
end

# Metrics dictionary
all_metrics = Dict(
    :error => calculate_error,
    :abs_error => calculate_abs_error,
    :sqr_error => calculate_sqr_error,
    :ap_error => calculate_abs_percent_error,
    :above_700 => (actual, predicted) -> calculate_above_threshold(actual, predicted, 700),
    :above_900 => (actual, predicted) -> calculate_above_threshold(actual, predicted, 900)
)



function apply_metrics_to_df(df::DataFrame, target::Vector, model_columns::Vector; metrics::Vector{Symbol}=[:error, :abs_error, :sqr_error, :ap_error, :above_700, :above_900])
    result_df = deepcopy(df)
    for col in model_columns
        for metric_name in metrics
            metric_func = all_metrics[metric_name]
            metric_col_name = Symbol("$(col)_$(metric_name)")
            try
                result_df[!, metric_col_name] = metric_func(target, df[!, col])
            catch e
                println("Error calculating metrics for $col: $e")
            end
        end
    end
    return result_df
end
using DataFrames, Statistics, StatsBase
function durbin_watson(x::AbstractVector)
    n = length(x)
    diff_x = diff(x)
    dw = sum(diff_x .^ 2) / sum(x .^ 2)
    return dw
end

function summarize_metrics(df::DataFrame, model_columns::Vector; metrics::Vector{Symbol} = [:error, :abs_error, :sqr_error, :ap_error, :above_700, :above_900])
    col_summary = Dict{Symbol, Vector{Float64}}()
    N, M = size(df)
    nb_models = length(model_columns)

    for (idx, col) in enumerate(model_columns)
        println("Calculating Metrics for $col")
        df_cols = names(df)

        if idx == 1
            col_summary[Symbol("Max Prediction")] = Vector{Float64}(undef, nb_models)
            col_summary[Symbol("Min Prediction")] = Vector{Float64}(undef, nb_models)
        end
        col_summary[Symbol("Max Prediction")][idx] = maximum(df[!, col])
        col_summary[Symbol("Min Prediction")][idx] = minimum(df[!, col])

        for metric in metrics
            metric_col_name = "$(col)_$(metric)"

            if metric_col_name in df_cols
                if startswith(String(metric), "above")
                    if idx == 1
                        col_summary[Symbol("$(metric)_frequency")] = Vector{Float64}(undef, nb_models)
                    end

                    frequency = sum(df[!, metric_col_name])
                    col_summary[Symbol("$(metric)_frequency")][idx] = 100*frequency / N

                elseif endswith(String(metric), "error")
                    # quantiles = quantile(df[!, metric_col_name], [0.25, 0.5, 0.75])
                    if idx == 1
                        # col_summary[Symbol("$(metric)_quantile_0.25")] = Vector{Float64}(undef, nb_models)
                        # col_summary[Symbol("$(metric)_quantile_0.5")] = Vector{Float64}(undef, nb_models)
                        # col_summary[Symbol("$(metric)_quantile_0.75")] = Vector{Float64}(undef, nb_models)
                        col_summary[Symbol("$(metric)_mean")] = Vector{Float64}(undef, nb_models)
                        col_summary[Symbol("$(metric)_std")] = Vector{Float64}(undef, nb_models)
                        
                        if metric == :error
                            col_summary[Symbol("$(metric)_median")] = Vector{Float64}(undef, nb_models)
                            col_summary[Symbol("$(metric)_skewness")] = Vector{Float64}(undef, nb_models)
                            col_summary[Symbol("$(metric)_durbin_watson")] = Vector{Float64}(undef, nb_models)
                        end
                        if metric == :abs_error
                            col_summary[Symbol("$(metric)_max")] = Vector{Float64}(undef, nb_models)
                        end
                    end
                    # col_summary[Symbol("$(metric)_quantile_0.25")][idx] = quantiles[1]
                    # col_summary[Symbol("$(metric)_quantile_0.5")][idx] = quantiles[2]
                    # col_summary[Symbol("$(metric)_quantile_0.75")][idx] = quantiles[3]
                    col_summary[Symbol("$(metric)_mean")][idx] = mean(df[!, metric_col_name])
                    col_summary[Symbol("$(metric)_std")][idx] = std(df[!, metric_col_name])
                    if metric == :error
                        col_summary[Symbol("$(metric)_median")][idx] = median(df[!, metric_col_name])
                        col_summary[Symbol("$(metric)_skewness")][idx] = skewness(df[!, metric_col_name])
                        col_summary[Symbol("$(metric)_durbin_watson")][idx] = durbin_watson(df[!, metric_col_name])
                    end
                    if metric == :abs_error
                        col_summary[Symbol("$(metric)_max")][idx] = maximum(df[!, metric_col_name])
                    end
                else
                    if idx == 1
                        col_summary[Symbol("$(metric)_mean")] = Vector{Float64}(undef, nb_models)
                        col_summary[Symbol("$(metric)_std")] = Vector{Float64}(undef, nb_models)
                    end
                    col_summary[Symbol("$(metric)_mean")][idx] = mean(df[!, metric_col_name])
                    col_summary[Symbol("$(metric)_std")][idx] = std(df[!, metric_col_name])
                end
            end
        end
    end
    errors_summary = DataFrame(col_summary)
    
    errors_summary[!, :Model] = model_columns
    return errors_summary
end
function apply_and_summarize_metrics(results_combined::DataFrame, target::Vector, models::Vector; metrics::Vector{Symbol} =  [:error, :abs_error, :sqr_error, :ap_error, :above_700, :above_900])
    errors = apply_metrics_to_df(results_combined, target, models; metrics)
    errors_summary = summarize_metrics(errors, models; metrics)
    return metrics, errors, errors_summary
end

end