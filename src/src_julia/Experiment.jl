module SingleExperiment

    export Experiment, read_config

    abstract type Experiment end


        # expected_attributes::Dict{String, DataType}
        # preprocessing
        
        # project_name::String
        # model::Dict
        # data::Dict
        # hyperparameters::Any
        # metrics::Vector{String} # Assuming scorer is a function or a similar callable
        # execution::Dict
        # verbose::Bool    
            # Dict("train" => nothing, "test" => nothing

        # Experiment() = new(
        #     # Dict(
        #     #     "project_name" => String,
        #     #     "model" => Dict,
        #     #     "hyperparameters" => Dict,
        #     #     "data" => Dict,
        #     #     "metrics" => Dict,
        #     #     "execution" => Dict
        #     # ),
        #     nothing,
        #     "",
        #     Dict{String, Any}(),
        #     Dict("train" => nothing, "test" => nothing),
        #     Dict(),
        #     Dict{String,Any}(),
        #     Dict(),
        #     false
        # )
    

    # function Experiment(;preprocessing = nothing,
    #                     project_name::String = "",
    #                     model::Dict = Dict{Symbol, Any}(),
    #                     data::Dict = Dict("train" => nothing, "test" => nothing),
    #                     hyperparameters::Any = nothing,
    #                     metrics::Vector{String} = Vector{String}(), # Assuming scorer is a function or a similar callable
    #                     execution::Dict = Dict(),
    #                     verbose::Bool = false)
    #     Experiment(preprocessing, project_name, model, data, hyperparameters, metrics, execution, verbose)
    # end



    

end