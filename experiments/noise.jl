# How depolarizing noise on all spins affects cooling: the spin version of the multi-frequency noise figure of
# arXiv:2503.24330 (θ = π/3, g = 0.1, t = 10, R = 1, 11, 21). The interactions are weak here, so tau = 0.4
# changes the steady-state e by only 1e-4 (CoolingMap, N = 4).
const g = 0.1

function noisy(N, κ, R; D=16)
    model = Ising(N, π / 3)
    ϵ_m, ϵ_M = CoolingTNS.band(model)
    δ = (ϵ_M - ϵ_m) / R
    Δ = R == 1 ? [1.0] : [ϵ_m + δ * (r - 1 / 2) for r in 1:R]       # R = 1: resonant with the mode k = N/4
    return Run(; model, protocol=Protocol(:ZZ; g, t=10.0, Δ), method=Trotter(tau=0.4), noise=Depolarizing(κ),
               truncation=Truncation(maxdim=D), initial=:cold, n=150, every=5, M=64)
end

strengths = g^2 .* (0, 0.03, 0.1, 0.3, 1)
[[noisy(20, κ, R) for κ in strengths for R in (1, 11, 21)];
 [noisy(20, κ, 11; D=32) for κ in strengths[3:5]];            # truncation
 [noisy(100, κ, 11) for κ in strengths]]                      # size
