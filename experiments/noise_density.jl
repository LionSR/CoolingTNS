# The runs of noise_convergence.jl with a density operator, which averages over the noise exactly. Only the random
# Δ_r and t_m remain, and the average over the cycles takes care of them, so few repetitions are enough.
include("free_chain.jl")
[free_chain(20, THIRD, equidistant(THIRD, 10.0); g=0.025, t=10.0, κ=x * 0.025^2, n=400, initial=:mixed, D, state=DensityOperator, M=4)
 for D in (16, 32, 64, 128) for x in (0.3, 1.0, 3.0, 10.0)]
