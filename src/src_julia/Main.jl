# function main()
#     if length(ARGS) == 1
#         config_file = ARGS[1]
#         println("Training Model using config file: ", config_file)
#     else
#         println("Specify Config file")
#     end

#     # Make sure that Experiment and its methods are defined somewhere in your Julia code.
#     experiment = Experiment()
#     experiment.read_config(config_file)
#     experiment.get_data()
#     experiment.train()
#     experiment.evaluate()
# end

# # This block checks if this script is being run as a main script and not being included elsewhere
# if abspath(PROGRAM_FILE) == abspath(@__FILE__)
#     main()
# end

baseDir = @__DIR__
@info "Starting in $baseDir"

# cd(baseDir)

# push!(LOAD_PATH, pwd())
include("./SingleExperiment.jl")
using .SingleExperiment

exp1 = Experiment()
@show exp1
config = read_config("../../config_files/julia_test.yaml")
@show config

@show exp2 = Experiment(;config...)

# someType=SomeType(field1="aaa")
# runModel(someType)