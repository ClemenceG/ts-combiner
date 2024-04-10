using Pkg
pkg"add PyCall"
Pkg.generate("JuliaModels")


module JuliaModels

using JuMP, HiGHS

export fit_model

function train_lin_reg(X, y)
    model = Model(HiGHS.Optimizer)

    @variable(model, coef[1:size(X, 2)] >= 0)
    @objective(model, Min, sum((X*coef - y).^2))
    @constraint(model, sum(coef) <= 1)
    optimize!(model)
    @assert is_solved_and_feasible(model)
    return value.(coef)
end

# function evaluate()

export train_lin_reg
end # module