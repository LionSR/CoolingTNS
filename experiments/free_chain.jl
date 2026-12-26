# The free chain Ising(N, θ) in the settings of the Gaussian calculations, for the files that reproduce their figures.
# Those use couplings down to g = 1e-4. The steady state does not depend on g at weak coupling, and a cycle cools
# by about (gt)², so larger g reach the same steady state in a number of cycles that a trajectory can run.
const THIRD = π / 3

ϵ(θ, q) = √(1 + sin(2θ) * cos(q))
"""The `Δ_r = ϵ(πr/(R+1))` of arXiv:2503.24330."""
resonant(θ, R) = [ϵ(θ, π * r / (R + 1)) for r in 1:R]
"""Equidistant `Δ_r` over the band widened by `δ` on both sides, as in arXiv:2606.20551, by default one per linewidth."""
function equidistant(θ, t; δ=0.1, R=frequencies_per_linewidth(ϵ(θ, 0) - ϵ(θ, π) + 2δ, t))
    return equidistant_frequencies(ϵ(θ, π) - δ, ϵ(θ, 0) + δ, R)
end
"""Cycles for the steady state with `R` frequencies, one per linewidth."""
enough(g, t, R) = round(Int, 200 + 20R * max(1, (0.5 / (g * t))^2), RoundUp)

# Noisy chains are density operators: at weak coupling trajectories are far too cold even at maxdim = 64, while a density
# operator changes by 2 % between maxdim = 16 and 64 (noise_convergence.jl, noise_density.jl).
function free_chain(N, θ, Δ; g, t, n, κ=0.0, V_SB=:ZZ, random_times=true, protocol=Protocol(V_SB; g, t, Δ, random_times), every=10,
                    state=κ > 0 ? DensityOperator : Trajectory, initial=state == DensityOperator ? :mixed : :cold,
                    D=state == DensityOperator ? 32 : 16, M=state == DensityOperator ? 4 : 32, cutoff=state == DensityOperator ? 1e-14 : 1e-9, seed=1)
    return Run(; model=Ising(N, θ), protocol, method=Trotter(tau=0.4),
               noise=Depolarizing(κ), state, truncation=Truncation(; maxdim=D, cutoff), initial, n=cld(n, every) * every, every, M, seed)
end
