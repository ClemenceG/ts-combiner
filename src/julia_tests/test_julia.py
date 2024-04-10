import julia
julia.install()

from julia import Main

# Import the Julia module
Main.include("LinearRegression.jl")
Main.using("LinearRegression")
