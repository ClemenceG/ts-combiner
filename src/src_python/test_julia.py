
print('heyy')

from julia import Main
Main.eval("include(\"./MyModels.jl\")")
from julia.Main import MyModels
# Main.eval("using .MyModels")
print('hy')
