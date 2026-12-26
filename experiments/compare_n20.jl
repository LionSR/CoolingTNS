# The protocols of published.jl on N = 20 with the parameters that are best for N = 3 in scripts/compare_methods.jl, not optimised
# again. Rows: θ/π, p_2, protocol, angle, t. The coupling is the exchange.
using CoolingTNS
BEST = [
    (0.28, 1e-3, multi_frequency, 1.0, 3.0), (0.28, 1e-3, single_frequency, 1.0, 3.0), (0.28, 1e-3, step_filtered, 1.0, 3.0),
    (0.28, 3e-4, multi_frequency, 1.0, 4.0), (0.28, 3e-4, single_frequency, 1.5, 6.0), (0.28, 3e-4, step_filtered, 1.0, 4.0),
    (0.3333, 1e-3, multi_frequency, 1.0, 2.0), (0.3333, 1e-3, single_frequency, 1.0, 2.0), (0.3333, 1e-3, step_filtered, 1.0, 2.0),
    (0.3333, 3e-4, multi_frequency, 1.0, 4.0), (0.3333, 3e-4, single_frequency, 1.5, 6.0), (0.3333, 3e-4, step_filtered, 1.0, 3.0)]
function run_at(θ, p_2, protocol, angle, t, D)
    m = Ising(20, θ * π)
    p = protocol(m, exchange(m.h; sites=1:m.N); angle, t)
    # Only a random protocol needs repetitions.
    return Run(; model=m, protocol=p, method=CoolingTNS.Trotter(tau=1.0), state=DensityOperator, noise=GateErrors(p_2 / 10, p_2),
               truncation=Truncation(cutoff=1e-14, maxdim=D), initial=:mixed, n=60, M=protocol == multi_frequency ? 8 : 1)
end
[run_at(best..., D) for D in (32, 64, 128) for best in BEST]
