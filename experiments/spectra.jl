# E_k, e_k and α_k against k: Figs. 3, 4, 7, 8 of arXiv:2503.24330 and the row g = 0.01 of its Fig. 12.
include("free_chain.jl")
spectrum(R; options...) = free_chain(40, THIRD, resonant(THIRD, R); options...)

[spectrum(1; g=0.01, t=20.0, n=1000, random_times=false, initial=:hot, D=32);   # Fig. 3
 spectrum(1; g=0.025, t=20.0, n=1000, initial=:hot, D=32);                       # Fig. 4
 spectrum(1; g=0.025, t=20.0, n=1000, initial=:hot);                             # its truncation
 spectrum(3; g=0.01, t=50.0, n=2000, initial=:hot);                              # Fig. 7
 spectrum(9; g=0.01, t=50.0, n=2000, initial=:hot);                              # Fig. 8
 spectrum(9; g=0.0025, t=200.0, n=1000);
 [free_chain(20, THIRD, resonant(THIRD, R); g=0.01, t=50.0, κ, n=3000) for κ in (0.0, 3e-5, 1e-4) for R in (1, 11)]]
