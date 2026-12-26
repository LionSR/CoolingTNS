# e against the number R of frequencies, Fig. 9 of arXiv:2503.24330, and against their spacing, Fig. 8 of arXiv:2606.20551.
include("free_chain.jl")
[[free_chain(20, THIRD, resonant(THIRD, R); g, t=50.0, n) for (g, n) in ((0.01, 2000), (0.1, 500)) for R in (1, 3, 5, 11, 21, 41)];
 [free_chain(20, THIRD, equidistant(THIRD, 20.0; R); g=0.025, t=20.0, κ=0.1 * 0.025^2, n=1000) for R in (2, 3, 4, 5, 6, 8, 11, 21, 41)]]
