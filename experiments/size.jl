# e against N, Fig. 10 of arXiv:2503.24330 with random frequencies, without and with noise.
include("free_chain.jl")
function sized(N, g, t, κ)
    Δ = equidistant(THIRD, t)
    return free_chain(N, THIRD, Δ; g, t, κ, n=enough(g, t, length(Δ)))
end
[sized(N, g, t, x * g^2) for (g, t, x) in ((0.05, 10.0, 0.0), (0.025, 20.0, 0.0), (0.05, 10.0, 0.1)) for N in (10, 20, 40, 100)]
