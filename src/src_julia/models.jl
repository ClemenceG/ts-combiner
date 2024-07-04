module MyModels
using JuMP, HiGHS
using GLM: lm, coef
using LinearAlgebra
using Statistics

export backslash, inverse, glm, pseudo_inverse, cholesky_decomposition, qr_decomposition, linear_constrained
export predict, get_model



function backslash(X, y; fit_intercept=true, lambda=1.0) # Unstable for size(X, 2) = 1
    if fit_intercept
        X = [X ones(size(X, 1))]
    end
    (N = size(X, 1)) == length(y) || throw(DimensionMismatch())

    w = get_weighting(lambda, size(X, 1))
    w = sqrt.(w)

    coef_ = (w .* X) \ (w .* y)

    if !fit_intercept
        push!(coef_, 0)
    end
    return coef_
end

function inverse(X, y; fit_intercept=true, lambda=1.0)
    if fit_intercept
        X = [X ones(size(X, 1))]
    end
    w = get_weighting(lambda, size(X, 1))

    coef_ = inv(X' * Diagonal(w) * X) * (X' * Diagonal(w) * y)

    if !fit_intercept
        push!(coef_, 0)
    end
    return coef_
end
function glm(X, y; fit_intercept=true, lambda=1.0)
    if fit_intercept
        X = [X ones(size(X, 1))]
    end
    w = get_weighting(lambda, size(X, 1))
    coef_ = coef(lm(X, y; wts=w))
    
    if !fit_intercept
        push!(coef_, 0)
    end
    return coef_
end
function pseudo_inverse(X, y; fit_intercept=true, lambda=1.0)
    if fit_intercept
        X = [X ones(size(X, 1))]
    end
    w = get_weighting(lambda, size(X, 1))
    coef_ = pinv(X'  * Diagonal(w) * X) * (X'  * Diagonal(w) * y)
    
    if !fit_intercept
        push!(coef_, 0)
    end
    return coef_
end
function cholesky_decomposition(X, y; fit_intercept=true, lambda=1.0)
    if fit_intercept
        X = [X ones(size(X, 1))]
    end
    w = get_weighting(lambda, size(X, 1))

    coef_ = cholesky(Hermitian(X'  * Diagonal(w) * X)) \ (X' * Diagonal(w) * y)
    
    if !fit_intercept
        push!(coef_, 0)
    end
    return coef_
end

function qr_decomposition(X, y; fit_intercept=true, lambda=1.0)
    if fit_intercept
        X = [X ones(size(X, 1))]
    end
    w = get_weighting(lambda, size(X, 1))

    coef_ = qr(w .* X, Val{true}()) \ (w .*y)
    # coef_ = qr(X, Val{true}()) \ y
    if !fit_intercept
        push!(coef_, 0)
    end
    return coef_
end

function linear_constrained(X, y; fit_intercept=true, time_limit_sec=60.0, lambda=1.0)
    if fit_intercept
        X = [X ones(size(X, 1))]
    end

    w = get_weighting(lambda, size(X, 1))

    model = Model(HiGHS.Optimizer)
    set_time_limit_sec(model, time_limit_sec)

    @variable(model, coef[1:size(X, 2)] >= 0)
    # @objective(model, Min, sum(w.*(X*coef - y).^2))
    @objective(model, Min, sum((X*coef - y).^2))

    @constraint(model, sum(coef) <= 1)
    optimize!(model)
    @assert is_solved_and_feasible(model)
    coef_ = value.(coef)

    if !fit_intercept
        push!(coef_, 0)
    end
    return coef_
end

function get_weighting(lambda::Float64, n::Int)
    0 < lambda <= 1.0 ? nothing : throw(AssertionError("Lambda must be between 0 and 1.0"))
    w = fill(lambda, n).^sort(1:n, rev=true)
    return w
end

const models = Dict(
#     ## OLS Models
    :backslash => (X, y; fit_intercept=true) -> backslash(X, y; fit_intercept=fit_intercept),
    :inverse =>  (X, y; fit_intercept=true)->inverse(X, y; fit_intercept=fit_intercept),
    :glm => (X, y; fit_intercept=true) -> glm(X, y; fit_intercept=fit_intercept),
#     # :pseudo_inverse => (X, y) -> pinv(X' * X) * (X' * y),
    :pseudo_inverse => (X, y; fit_intercept=true) -> pseudo_inverse(X, y; fit_intercept=fit_intercept),
    :cholesky_decomposition =>  (X, y; fit_intercept=true) -> cholesky_decomposition(X, y; fit_intercept=fit_intercept),
    :qr_decomposition =>  (X, y; fit_intercept=true) -> qr_decomposition(X, y; fit_intercept=fit_intercept),
    :linear_constrained =>  (X, y; fit_intercept=true) -> linear_constrained(X, y; fit_intercept=fit_intercept)
)

function get_model(name::Symbol)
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



end