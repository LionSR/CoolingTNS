# Error budget of the cooled steady state: how much energy does each error of the hardware cost? Exact maps of small chains.
#
#   julia --project=. scripts/error_budget.jl <N> <θ/π> <angle> <t> [T]   # writes Results/error_budget/<arguments>.csv
#
# single_frequency with the exchange coupling: symmetric steps tau = 1 that aim at H_S, or with T the kicked chain with the period T, whose
# target is its Floquet Hamiltonian. e is the relative energy of the target. For weak errors e = e_0 + Σ χ p, one coefficient χ per kind of error. If every spin is
# heated at a rate per cycle that does not depend on N, and cooled at the rate α, χ does not depend on N either.
using CoolingTNS, LinearAlgebra
using CoolingTNS: depolarizing, phase_damping, amplitude_damping, system_spectrum

const CHANNELS = ("two-spin depolarizing" => p -> KrausErrors(round=depolarizing(p)),
                  "two-spin phase damping" => p -> KrausErrors(round=phase_damping(p)),
                  "two-spin amplitude damping" => p -> KrausErrors(round=amplitude_damping(p)),
                  "one-spin depolarizing" => p -> KrausErrors(pulse=depolarizing(p)),
                  "bath reset" => p -> KrausErrors(reset=p))
const PS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)

function main(N, θ, angle, t, T=0.0)
    m, method = Ising(N, θ * π), iszero(T) ? CoolingTNS.Trotter(tau=1.0) : Kicked(T)
    protocol(m) = single_frequency(m, exchange(m.h; sites=1:N); angle, t)
    (; values, vectors) = system_spectrum(method, m)
    H, E_GS = vectors * Diagonal(values) * vectors', minimum(values)
    X = assemble([OperatorTerm(m.h, i => "X") for i in 1:N], N)
    zz = assemble([OperatorTerm(m.J, i => "Z", i + 1 => "Z") for i in 1:N-1], N)
    variance(A, ρ) = real(tr(A * A * ρ) - tr(A * ρ)^2)
    function record(io, kind, p, map)
        (; ρ, α) = steady_state(map; tol=1e-8)
        e = relative_energy(real(tr(H * ρ)), E_GS)
        # standard deviation of e in one shot of each of the two settings, ZZ and X
        σ = √(variance(zz, ρ) + variance(X, ρ)) / abs(E_GS)
        println(io, join((N, θ, angle, t, T, kind, p, e, α, σ), ";"))
        flush(io)
    end
    open(joinpath(mkpath("Results/error_budget"), "$(N)_$(θ)_$(angle)_$(t)_$T.csv"), "w") do io
        println(io, "N;θ;angle;t;T;error;p;e;α;σ")
        record(io, "none", 0.0, CoolingMap(m, protocol(m), method))
        for (kind, noise) in CHANNELS, p in PS
            record(io, kind, p, CoolingMap(m, protocol(m), method; noise=noise(p)))
        end
        # every two-spin angle too large by the factor 1 + δ, the energy measured with the right H_S
        p = protocol(m)
        for δ in (-0.05, -0.02, -0.01, 0.01, 0.02, 0.05)
            wrong = ModulatedProtocol(p.V; g=p.g * (1 + δ), p.f, p.t, p.Δ)
            record(io, "two-spin angle", δ, CoolingMap(Ising(N; J=m.J * (1 + δ), h=m.h), wrong, method))
        end
    end
end
main(parse(Int, ARGS[1]), parse.(Float64, ARGS[2:end])...)
