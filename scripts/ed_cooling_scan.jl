# Steady state of the averaged cycle ℰ (src/cooling_map.jl) for small systems.
#
#   julia --project=. scripts/ed_cooling_scan.jl ising      # e against t, g and R at N = 4
#   julia --project=. scripts/ed_cooling_scan.jl rydberg    # native circuit, projector Ising model, N = 4

using CoolingTNS, LinearAlgebra, Printf

function report(m, protocol, method=TDVP(); label="")
    (; ρ, α) = steady_state(CoolingMap(m, protocol, method))
    e = relative_energy(real(tr(assemble(H_S(m), m.N) * ρ)), ground_state_energy(m))
    @printf("%-14s g=%-6.3g t=%-5.3g R=%-3d e=%.4f α=%.4f\n", label, protocol.g, protocol.t, length(protocol.Δ), e, α)
end

function ising(m=Ising(4))
    window(t) = equidistant_frequencies(m, frequencies_per_linewidth(4.8, t); margin=0.4)
    for t in (2.0, 5.0, 10.0, 20.0)
        report(m, Protocol(:ZZ; g=0.5 / t, t, Δ=window(t)); label="window")
        report(m, Protocol(:ZZ; g=0.5 / t, t, Δ=resonant_frequencies(m, 4)); label="modes")
    end
    foreach(g -> report(m, Protocol(:ZZ; g, t=10.0, Δ=window(10.0)); label="strength"), (0.025, 0.1, 0.2))
end

function rydberg(m=ProjectorIsing(4))
    for (g, t, r) in ((5.4, 0.27, 2), (3.0, 0.5, 3), (2.0, 1.0, 6), (1.0, 2.0, 12))
        protocol = Protocol(:NN; g, t, Δ=[6.8])
        report(m, protocol, NativeCircuit(; slices=r); label="native r=$r")
        report(m, protocol; label="continuous")
    end
end

foreach(name -> getfield(Main, Symbol(name))(), isempty(ARGS) ? ["ising", "rydberg"] : ARGS)
