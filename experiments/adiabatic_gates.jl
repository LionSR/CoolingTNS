# Adiabatic preparation as a circuit, with the gate errors of compare_large.jl: from the product state at θ = π/2, along θ(s), in the time T.
using CoolingTNS
adiabatic(θ, p_2, T, tau) = Run(; model=Ising(40, θ * π), protocol=Ramp(π / 2, T), method=CoolingTNS.Trotter(; tau), noise=GateErrors(p_2 / 10, p_2),
                                truncation=Truncation(cutoff=1e-9, maxdim=32), initial=:cold, n=0, M=128)
[adiabatic(θ, p_2, T, tau) for θ in (1 / 6, 0.28, 1 / 3) for p_2 in (3e-4, 1e-3, 3e-3) for tau in (0.5, 1.0) for T in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 40.0)]
