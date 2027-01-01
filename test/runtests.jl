# All tests, or the named files: julia --project=. test/runtests.jl exact fermions
const FILES = ["exact", "fermions", "density", "trajectories", "modulated", "feedback"]
for file in (isempty(ARGS) ? FILES : ARGS)
    include("$file.jl")
end
