# e against θ with one frequency, Figs. 5 and 6 of arXiv:2503.24330. ZZ commutes with H_S at θ = 0 and YY does not.
include("free_chain.jl")
[free_chain(20, θ, [1.0]; g, t=20.0, n=1000, V_SB)
 for (g, V_SB) in ((0.025, :ZZ), (0.025, :YY), (0.1, :ZZ)) for θ in π .* (0.02:0.046:0.48)]
