module MyModels



using LinearAlgebra
using GLM: coef, lm
using HiGHS
using JuMP

export AbstractExperiment, LinearRegression, modelFunctions, stable_ols, backslash, glm, inverse, pseudo_inverse, cholesky_decomposition, qr_decomposition, predict

const stable_ols = [:backslash, :glm, :pseudo_inverse, :qr_decomposition]
abstract type AbstractExperiment end
abstract type LinearRegression <: AbstractExperiment end


############# OLS ################
# Non Constrained, Assumption: noise normal distributed, linear independent features
mutable struct backslash <: LinearRegression
    alpha::Vector{Float64}
    intercept::Bool
    backslash(X, y) = new(X \ y, false)
end

mutable struct glm <: LinearRegression
    alpha::Vector{Float64}
    intercept::Bool
    glm(X, y) = new(coef(lm(X, y)), false)
end

mutable struct inverse  <: LinearRegression
    alpha::Vector{Float64}
    intercept::Bool
    inverse(X, y) = new(inv(X' * X) * (X' * y), false)
end

mutable struct pseudo_inverse <: LinearRegression
    alpha::Vector{Float64}
    intercept::Bool
    pseudo_inverse(X, y) = new(pinv(X' * X) * (X' * y), false)
end

mutable struct cholesky_decomposition <: LinearRegression
    alpha::Vector{Float64}
    intercept::Bool
    cholesky_decomposition(X, y) = new(cholesky(Hermitian(X' * X)) \ (X' * y), false)
end

mutable struct qr_decomposition <: LinearRegression
    alpha::Vector{Float64}
    intercept::Bool
    qr_decomposition(X, y) = new(qr(X, Val{true}()) \ y, false)
end

mutable struct linear_constrained <: LinearRegression 
    alpha::Vector{Float64}
    intercept::Bool
    model::Model
end

function linear_constrained(X, y)
    model = Model(HiGHS.Optimizer)

    @variable(model, coef[1:size(X, 2)] >= 0)
    @objective(model, Min, sum((X*coef - y).^2))
    @constraint(model, sum(coef) <= 1)
    optimize!(model)
    @assert is_solved_and_feasible(model)
    linear_constrained(value.(coef), false, model)
end

function predict(model::LinearRegression, X)
    y_pred = X * model.alpha
    if model.intercept
        y_pred .+= model.alpha[end]
    end
    return y_pred
end
# function backslash(X, y)
#     return X \ y
# end
# function inverse(X, y)
#     return inv(X' * X) * (X' * y)
# end
# function glm(X, y)
#     return GLM.coef(lm(X, y)) 
# end
# function pseudo_inverse(X, y)
#     return pinv(X' * X) * (X' * y)
# end
# function cholesky_decomposition(X, y)
#     return cholesky(Hermitian(X' * X)) \ (X' * y)
# end
# function qr_decomposition(X, y)
#     return qr(X, Val{true}()) \ y
# end

# const model_functions = Dict(
#     ## OLS Models
#     :backslash =>  backslash(X, y),
#     :inverse => inverse(X, y),
#     :glm => glm(X, y),
#     # :pseudo_inverse => (X, y) -> pinv(X' * X) * (X' * y),
#     :pseudo_inverse =>  pseudo_inverse(X, y),
#     :cholesky_decomposition => cholesky_decomposition(X, y),
#     :qr_decomposition => qr_decomposition(X, y)
# )

end

