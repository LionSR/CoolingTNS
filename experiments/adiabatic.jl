# Adiabatic preparation with the same noise as in optimum.jl, from θ = π/2 to π/3 and across the transition to π/6.
# The start is the ground state at π/2 or what cooling reaches there with this noise.
include("free_chain.jl")
function ramp(θ, T, κ, cooled)
    cooling = cooled ? Protocol(:ZZ; g=0.1, t=5.0, Δ=[1.0]) : nothing       # the spins are independent at π/2: one frequency is enough
    return Run(; model=Ising(20, θ), protocol=Ramp(π / 2, T, cooling), method=Trotter(tau=0.4), noise=Depolarizing(κ),
               truncation=Truncation(maxdim=32), initial=:cold, n=cooled ? 100 : 0, M=64)
end
[ramp(θ, T, κ, cooled) for κ in (0.0, 1e-5, 1e-4, 1e-3, 1e-2) for θ in (THIRD, π / 6) for cooled in (false, true)
 for T in (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0) if κ > 0 || !cooled]
