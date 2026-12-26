# Optimal e for given noise κ at gt = 0.5, Fig. 4 of arXiv:2606.20551, and e as a function of κ/g², its Fig. 9.
include("free_chain.jl")
function noisy_chain(g, t, κ)
    Δ = equidistant(THIRD, t)
    return free_chain(20, THIRD, Δ; g, t, κ, n=enough(g, t, length(Δ)))
end
[[noisy_chain(0.5 / t, t, κ) for κ in (1e-5, 1e-4, 1e-3, 1e-2) for t in (2.5, 5.0, 10.0, 20.0, 40.0)];
 [noisy_chain(g, 10.0, x * g^2) for g in (0.025, 0.1) for x in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]]
