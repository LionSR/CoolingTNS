include("common.jl")

@testset "Every density method follows the exact density matrix" begin
    m = Ising(3)
    noisy_native = (ProjectorIsing(3), Protocol(:NN; g=2.0, t=0.8, Δ=[6.8]), NativeCircuit(slices=3), PulseErrors(0.01), PLUS)
    ising(coupling, method) = (m, Protocol(coupling; g=0.4, t=0.8, Δ=[3.0, 5.0]), method, Noiseless(), MINUS)
    cases = [ising(:ZZ, Trotter(tau=0.2)), ising(:YY, Trotter(tau=0.2)), ising(:ZZ, TDVP(tau=0.1)), noisy_native,
             (RydbergChain(3; Ω=2.0, Δ=1.0, V=3.0), Protocol(:NN; g=0.5, t=0.8, Δ=[2.0]), TDVP(tau=0.1), Noiseless(), :mixed),
             (m, Protocol(:ZZ; g=0.4, t=0.8, Δ=[3.0, 5.0]), Trotter(tau=0.4), Depolarizing(0.02), MINUS)]
    for (model, protocol, method, noise, initial) in cases
        cycles = draw_cycles(Xoshiro(1), protocol, 3)
        exact = cool!(ExactDensity(model; initial), model, protocol, method, cycles; noise).E
        for State in (PurifiedDensity, DensityOperator)
            # Noise fills the Kraus legs, so the noisy purified state is truncated and less accurate.
            truncated = !(noise isa Noiseless) && State == PurifiedDensity
            truncation = truncated ? Truncation(cutoff=1e-8, maxdim=32, kraus=16) : accurate(State)
            result = cool!(State(model; initial, truncation), model, protocol, method, cycles; noise).E
            @test result ≈ exact atol = truncated ? 1e-2 : 1e-6
        end
    end
end
