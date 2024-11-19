module MyModels
using JuMP, HiGHS
using GLM: lm, coef
using LinearAlgebra
using Statistics

export inverse, glm, pseudo_inverse, cholesky_decomposition, qr_decomposition, mse_sum_positive, mse_positive
export predict, get_model

const models = Dict(
    "GLM with Gaussian Link" => (X, y; fit_intercept=true) -> glm(X, y; fit_intercept=fit_intercept),
    "Minimum Norm Solution" =>  (X, y; fit_intercept=true) -> qr_decomposition(X, y; fit_intercept=fit_intercept),
    "Constrained Min SE (pos equal)" =>  (X, y; fit_intercept=true, time_limit_sec=60.0) -> se_sum_positive(X, y; time_limit_sec=time_limit_sec, lambda=1.0),
    "Constrained Min SE (pos)" =>  (X, y; fit_intercept=true, time_limit_sec=10.0) -> se_positive(X, y; fit_intercept=true, time_limit_sec=time_limit_sec, lambda=1.0),
)

function glm(X::Array, y::Array; fit_intercept=true::Bool, lambda=1.0::Float64)
    if !fit_intercept
        X = [X ones(size(X, 1))]
    end
    if lambda == 1.0
        coef_ = coef(lm(X, y))
    else
        w = get_weighting(lambda, size(X, 1))
        coef_ = coef(lm(X, y; wts=w))
    end
    
    if fit_intercept
        push!(coef_, 0)
    end
    return coef_
end

function qr_decomposition(X::Array, y::Array; fit_intercept=true::Bool, lambda=1.0::Float64)
    if !fit_intercept
        X = [X ones(size(X, 1))]
    end
    if lambda == 1.0
        coef_ = qr(X, Val{true}()) \ y
    else
        w = get_weighting(lambda, size(X, 1))
        coef_ = qr(w .* X, Val{true}()) \ (w .* y)
    end
    # coef_ = qr(X, Val{true}()) \ y
    if fit_intercept
        push!(coef_, 0)
    end
    return coef_
end

function se_sum_positive(X::Array, y::Array; fit_intercept=true::Bool, time_limit_sec=10.0::Float64, lambda=1.0::Float64)

    # w = lambda == 1.0 ? w : get_weighting(lambda, size(X, 1))
    X = hcat(X, ones(size(X, 1)))


    model = Model(HiGHS.Optimizer)
    set_attribute(model, MOI.Silent(), true)
    set_attribute(model, "time_limit", time_limit_sec)
    set_time_limit_sec(model, time_limit_sec)
    MOI.set(model, MOI.Silent(), true)
    
    @variable(model, coef[1:size(X, 2)] >= -50000)

    @objective(model, Min, sum((X*coef - y).^2) * 10e-3)

    if (fit_intercept)
        @constraint(model, coef[end] == 0)
    end
    @constraint(model, sum(coef[1:(size(X,2)-1)]) <= 1)
    @constraint(model, coef[1:(size(X,2)-1)] >= 0)

    optimize!(model)
    @assert is_solved_and_feasible(model)
    # @show solution_summary(model)
    coef_ = value.(coef)
    # push!(coef_)
    return coef_
end

function se_positive(X::Array, y::Array; fit_intercept=true::Bool, time_limit_sec=10.0::Float64, lambda=1.0::Float64)

    X = hcat(X, ones(size(X, 1)))

    # w = lambda == 1.0 ? w : get_weighting(lambda, size(X, 1))

    model = Model(HiGHS.Optimizer)
    set_time_limit_sec(model, time_limit_sec)
    MOI.set(model, MOI.Silent(), true)

    @variable(model, coef[1:size(X, 2)] >= 0)
    # @objective(model, Min, sum(w.*(X*coef - y).^2))
    @objective(model, Min, sum((X*coef - y).^2)*10e-3)

    if fit_intercept
        @constraint(model, coef[end] == 0)
    end
    @constraint(model, coef[1:(size(X, 2)-1)] >=0 )

    optimize!(model)
    @assert is_solved_and_feasible(model)

    coef_ = value.(coef)

    return coef_
end


function get_weighting(lambda::Float64, n::Int)
    0 < lambda <= 1.0 ? nothing : throw(AssertionError("Lambda must be between 0 and 1.0"))
    w = fill(lambda, n).^sort(1:n, rev=true)
    return w
end



function get_model(name::String)
    return models[name]
end

function predict(coef_::Vector{Float64}, X::Matrix{Float64})
    if size(coef_, 1) == size(X, 2) + 1
        coefs = coef_[1:end-1]
        intercept = coef_[end]
    else
        coefs = coef_
        intercept = 0
    end
    return X * coefs .+ intercept
end

mutable struct pcr
    coefs_::Vector{Float64}
    means_::Vector{Float64}
end

# ####################### DONT USE #######################
function pseudo_inverse(X, y; fit_intercept=true, lambda=1.0)
    if !fit_intercept
        X = [X ones(size(X, 1))]
    end
    w = get_weighting(lambda, size(X, 1))
    
    coef_ = pinv(X'  * Diagonal(w) * X) * (X'  * Diagonal(w) * y)
    
    if fit_intercept
        push!(coef_, 0)
    end
    return coef_
end
function cholesky_decomposition(X, y; fit_intercept=true, lambda=1.0)
    if !fit_intercept
        X = [X ones(size(X, 1))]
    end
    w = get_weighting(lambda, size(X, 1))

    coef_ = cholesky(Hermitian(X'  * Diagonal(w) * X)) \ (X' * Diagonal(w) * y)
    
    if fit_intercept
        push!(coef_, 0)
    end
    return coef_
end
# Don't Use:
function inverse(X, y; fit_intercept=true, lambda=1.0)
    if !fit_intercept
        X = [X ones(size(X, 1))]
    end
    w = get_weighting(lambda, size(X, 1))

    coef_ = inv(X' * Diagonal(w) * X) * (X' * Diagonal(w) * y)

    if fit_intercept
        push!(coef_, 0)
    end
    return coef_
end
# Don't Use:
function backslash(X, y; fit_intercept=true, lambda=1.0) # Unstable for size(X, 2) = 1
    if !fit_intercept
        X = [X ones(size(X, 1))]
    end
    (N = size(X, 1)) == length(y) || throw(DimensionMismatch())

    w = get_weighting(lambda, size(X, 1))
    w = sqrt.(w)

    coef_ = (w .* X) \ (w .* y)

    if fit_intercept
        push!(coef_, 0)
    end
    return coef_
end

end