# Does the multi-frequency protocol need random times, or only random frequencies? The runs of multi_frequency in experiments/compare_n20.jl
# (random t_m) again with a fixed t. Rows: θ/π, p_2, angle, t.
using CoolingTNS
function fixed_time(θ, p_2, angle, t, D)
    m = Ising(20, θ * π)
    return Run(; model=m, protocol=multi_frequency(m, exchange(m.h; sites=1:m.N); angle, t, random_times=false), method=CoolingTNS.Trotter(tau=1.0),
               state=DensityOperator, noise=GateErrors(p_2 / 10, p_2), truncation=Truncation(cutoff=1e-14, maxdim=D), initial=:mixed, n=60, M=8)
end
[fixed_time(x..., D) for D in (32, 64, 128) for x in ((0.28, 1e-3, 1.0, 3.0), (0.28, 3e-4, 1.0, 4.0), (0.3333, 1e-3, 1.0, 2.0), (0.3333, 3e-4, 1.0, 4.0))]
