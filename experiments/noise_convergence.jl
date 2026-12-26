# Is the noisy steady state of optimum.jl converged? Cold and mixed starts must agree, and a larger Dmax must not change e.
# At N = 4 the bond dimension never exceeds 16, so those runs are exact up to the sampling.
include("free_chain.jl")
function noisy(N, κ_over_g², D, initial; g=0.025, t=10.0, n=600)
    return free_chain(N, THIRD, equidistant(THIRD, t); g, t, κ=κ_over_g² * g^2, n, D, initial, state=Trajectory)
end
[noisy(N, x, D, initial) for x in (0.3, 1.0, 3.0, 10.0)
 for (N, D, initial) in ((4, 16, :cold), (4, 16, :mixed), (20, 16, :mixed), (20, 32, :cold), (20, 32, :mixed), (20, 64, :cold), (20, 64, :mixed))]
