# The protocols of published.jl on N = 40 with N ancillas, each optimised again on one grid of coupling angles and cycle times.
# Exchange coupling, tau = 1, and the gate errors of scripts/compare_methods.jl. compare_large_best.jl repeats the best ones.
using CoolingTNS
const PROTOCOLS = [
    multi_frequency,
    (m, V; x...) -> multi_frequency(m, V; random_times=false, x...),
    single_frequency,
    step_filtered,
    (m, V; x...) -> gaussian_filtered(m, V; random_frequencies=false, x...),
    (m, V; x...) -> gaussian_filtered(m, V; random_frequencies=true, x...),
    band_filtered,
    (m, V; x...) -> band_filtered(m, V; rewind=true, x...)]

function large(protocol, θ, p_2, angle, t; N=40, D=64, M=4, every=1, state=DensityOperator, cutoff=1e-14, initial=:mixed, seed=1)
    m = Ising(N, θ * π)
    p = protocol(m, exchange(m.h; sites=1:N); angle, t)
    is_random = p.random_times || length(p.Δ) > 1            # only these need repetitions
    return Run(; model=m, protocol=p, method=CoolingTNS.Trotter(tau=1.0), state, noise=GateErrors(p_2 / 10, p_2),
               truncation=Truncation(; cutoff, maxdim=D), initial, n=max(40, ceil(Int, 240 / t)), every, M=is_random || state == Trajectory ? M : 1, seed)
end
[large(protocol, θ, p_2, angle, t) for angle in (1.0, 1.5, 2.0) for t in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
 for p_2 in (3e-4, 1e-3, 3e-3) for θ in (1 / 6, 0.28, 1 / 3) for protocol in PROTOCOLS]
