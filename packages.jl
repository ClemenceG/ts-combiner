using Pkg

dependencies = [
    "CSV",
    "YAML",
    "ArgParse",
    "DataFrames",
    "Dates",
    "JuMP",
    "HiGHS",
    "LinearAlgebra",
    "Statistics",
    # "Plots",
    # "StatsPlots",
    "GLM",
    "StatsBase",
    "StatsModels",
    # "Distributions",
]

Pkg.add(dependencies)