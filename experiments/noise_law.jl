# Is the energy per gate error independent of N? single_frequency with the parameters of scripts/error_budget.jl (θ = π/3, angle 1.5, t = 6),
# two-spin errors only, so that e(p) = e_0 + χ p can be compared with the exact χ of N = 2 to 4.
using CoolingTNS
function noisy(N, p_2, D)
    m = Ising(N, 0.3333 * π)
    return Run(; model=m, protocol=single_frequency(m, exchange(m.h; sites=1:N); angle=1.5, t=6.0), method=CoolingTNS.Trotter(tau=1.0),
               state=DensityOperator, noise=GateErrors(0.0, p_2), truncation=Truncation(cutoff=1e-14, maxdim=D), initial=:mixed, n=30, M=1)
end
[noisy(N, p_2, D) for D in (32, 64) for N in (10, 20, 40) for p_2 in (0.0, 3e-4, 1e-3, 3e-3)]
