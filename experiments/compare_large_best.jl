# The best angles and times of every protocol in compare_large.jl, again with trajectories: the three best on N = 40, the best on N = 100.
# Needs its results. The density matrix there is a few percent too cold at D = 64, trajectories have converged at D = 16 in the steady state.
grid = include("compare_large.jl")
finished(run) = joinpath("Results", "compare_large", identifier(run) * ".csv")
e_of(run) = parse(Float64, match(r"e = ([0-9.]+)", late_average(finished(run)))[1])
# one row per protocol, θ and p_2, one column per angle and t
settings = vec([(protocol, θ, p_2, angle, t) for angle in (1.0, 1.5, 2.0) for t in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
                for p_2 in (3e-4, 1e-3, 3e-3) for θ in (1 / 6, 0.28, 1 / 3) for protocol in PROTOCOLS])
rows = length(PROTOCOLS) * 9
e_grid = e_of.(grid)
best(row) = partialsort(row:rows:length(grid), 1:3; by=k -> e_grid[k])
trajectories(k; N, M, D=16) = large(settings[k]...; N, M, D, state=Trajectory, cutoff=1e-9, initial=:cold)
[[trajectories(k; N=40, M=128) for row in 1:rows for k in best(row)];
 [trajectories(first(best(row)); N=100, M=64) for row in 1:rows]]
