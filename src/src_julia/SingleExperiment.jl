module SingleExperiment

    export Experiment, read_config
    import YAML

    mutable struct Experiment
        # expected_attributes::Dict{String, DataType}
        preprocessing
        
        project_name::String
        model::Dict
        data::Dict
        hyperparameters::Dict
        metrics::Dict{String,Any} # Assuming scorer is a function or a similar callable
        execution::Dict
        verbose::Bool    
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
    end

    function Experiment(;preprocessing = nothing,
                        project_name::String = "",
                        model::Dict = Dict{String, Any}(),
                        data::Dict = Dict("train" => nothing, "test" => nothing),
                        hyperparameters::Dict = Dict(),
                        metrics::Dict{String,Any} = Dict{String,Any}(), # Assuming scorer is a function or a similar callable
                        execution::Dict = Dict(),
                        verbose::Bool = false)
        Experiment(preprocessing, project_name, model, data, hyperparameters, metrics, execution, verbose)
    end
    # function set_config_attributes!(exp::Experiment, config::Dict)


    # end
    function read_config(config_file::String)
        config = nothing
        open(config_file, "r") do file
            config = YAML.load(file)
        end
        return config
    end

end