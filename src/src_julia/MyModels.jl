module MyModels
using JuMP, HiGHS
using GLM: lm, coef
using LinearAlgebra

export backslash, inverse, glm, pseudo_inverse, cholesky_decomposition, qr_decomposition, linear_constrained
export predict

function backslash(X, y)
    return X \ y
end
function inverse(X, y)
    return inv(X' * X) * (X' * y)
end
function glm(X, y)
    return coef(lm(X, y)) 
end
function pseudo_inverse(X, y)
    return pinv(X' * X) * (X' * y)
end
function cholesky_decomposition(X, y)
    return cholesky(Hermitian(X' * X)) \ (X' * y)
end
function qr_decomposition(X, y)
    return qr(X, Val{true}()) \ y
end


function predict(coefs::Vector{Float64}, X::Matrix{Float64})
    return X * coefs
end

function linear_constrained(X, y)
    model = Model(HiGHS.Optimizer)

    @variable(model, coef[1:size(X, 2)] >= 0)
    @objective(model, Min, sum((X*coef - y).^2))
    @constraint(model, sum(coef) <= 1)
    optimize!(model)
    @assert is_solved_and_feasible(model)
    return value.(coef)
end
const model_functions = Dict(
#     ## OLS Models
    :backslash => (X, y) -> backslash(X, y),
    :inverse => (X, y) ->inverse(X, y),
    :glm => (X, y) -> glm(X, y),
#     # :pseudo_inverse => (X, y) -> pinv(X' * X) * (X' * y),
    :pseudo_inverse => (X, y) -> pseudo_inverse(X, y),
    :cholesky_decomposition =>(X, y) -> cholesky_decomposition(X, y),
    :qr_decomposition => (X, y) -> qr_decomposition(X, y),
    :linear_constrained => (X, y) -> linear_constrained(X, y)
)
end