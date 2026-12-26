include("common.jl")

@testset "One term list gives the same matrix and MPO" begin
    for m in (Ising(4; hz=0.3), Ising(4; bc=:antiperiodic), ProjectorIsing(4), RydbergChain(4; Ω=1.0, Δ=0.7, V=2.0))
        sites = siteinds("S=1/2", 4)
        H = prod(assemble(H_S(m), sites))
        @test reshape(Array(H, prime.(sites)..., sites...), 16, 16) ≈ kernel(4, H_S(m))
    end
end

@testset "Trotter error is second order" begin
    m = Ising(3)
    protocol = Protocol(:ZZ; g=0.4, t=1.0, Δ=[4.0], random_times=false)
    run(method) = cool!(ExactDensity(m; initial=[1, 0]), m, protocol, method, draw_cycles(Xoshiro(1), protocol, 1)).E[end]
    error(tau) = abs(run(Trotter(; tau)) - run(TDVP()))
    @test 3.5 < error(0.1) / error(0.05) < 4.5
end

@testset "Cooling map" begin
    m = Ising(3)
    H = kernel(3, H_S(m))
    e(ρ) = relative_energy(real(tr(H * ρ)), ground_state_energy(m))
    protocol(coupling, t; random_times=true) = Protocol(coupling; g=0.5 / t, t, Δ=resonant_frequencies(m, 3), random_times)
    hot = product_density(MINUS, 3)

    single = Protocol(:ZZ; g=0.4, t=1.3, Δ=[3.0], random_times=false)
    state = ExactDensity(m; initial=MINUS)
    cool!(state, m, single, TDVP(), draw_cycles(Xoshiro(1), single, 1))
    @test CoolingMap(m, single)(hot) ≈ state.ρ
    averaged = Protocol(:ZZ; g=0.4, t=1.3, Δ=[3.0])
    midpoints = [2.6 * (k - 0.5) / 400 for k in 1:400]
    @test CoolingMap(m, averaged)(hot) ≈ mean(CoolingMap(m, Protocol(:ZZ; g=0.4, t, Δ=[3.0], random_times=false))(hot)
                                                   for t in midpoints) atol = 1e-4

    steady = [e(steady_state(CoolingMap(m, protocol(:ZZ, t))).ρ) for t in (5.0, 10.0, 20.0)]
    @test steady[1] > steady[2] > steady[3] > 0
    @test steady[2] < 0.02
    @test_throws ArgumentError steady_state(CoolingMap(m, protocol(:XX, 10.0)))   # XX conserves Π X_i
end

@testset "Depolarizing noise solves the master equation" begin
    m, κ, t, Δ = Ising(2; hz=0.3), 0.1, 0.8, 3.0
    protocol = Protocol(:ZZ; g=0.4, t, Δ=[Δ], random_times=false)
    # The generator of ρ̇ = -i[H, ρ] + (κ/2) Σ_j Σ_P (P_j ρ P_j - ρ) on 2 + 2 spins, column-stacked.
    d = 16
    H = CoolingTNS.exact_operator(H_SB(m, protocol.V_SB, protocol.g, Δ), 2)
    𝟙 = Matrix{ComplexF64}(I, d, d)
    L = -im * (kron(𝟙, H) - kron(transpose(H), 𝟙))
    for j in 1:4, P in ("X", "Y", "Z")
        P_j = Matrix(assemble([OperatorTerm(1, j => P)], 4))
        L += κ / 2 * (kron(conj(P_j), P_j) - I)
    end
    start = CoolingTNS.attach_bath!(ExactDensity(m; initial=MINUS), protocol.V_SB).ρ
    ρ = reshape(exp(L * t) * vec(start), d, d)
    expected = real(tr(kron(Matrix(I, 4, 4), Matrix(assemble(H_S(m), 2))) * ρ))
    error(method) = abs(cool!(ExactDensity(m; initial=MINUS), m, protocol, method, [(Δ, t)]; noise=Depolarizing(κ)).E[end] - expected)
    for Method in (TDVP, Trotter)
        coarse, fine = error(Method(tau=0.1)), error(Method(tau=0.05))
        @test fine < 1e-3
        @test 3.5 < coarse / fine < 4.5
    end
end

@testset "Adiabatic ramp" begin
    m = Ising(3, π / 3)
    exact(T; noise=Noiseless()) = energy(ramp!(ExactDensity(m; initial=MINUS), m, Ramp(π / 2, T), Trotter(tau=0.2); noise), m)
    e(T) = relative_energy(exact(T), ground_state_energy(m))
    @test e(200.0) < e(20.0) / 10 < e(2.0) / 10
    noise = Depolarizing(0.05)
    runs = [energy(ramp!(Trajectory(m; initial=MINUS, rng=Xoshiro(k)), m, Ramp(π / 2, 2.0), Trotter(tau=0.2); noise), m) for k in 1:200]
    @test abs(mean(runs) - exact(2.0; noise)) < 4std(runs) / √200
end

@testset "Fixed gate phases are the native circuit at a fixed time" begin
    m = ProjectorIsing(3; h=1.0)
    protocol = Protocol(:NN; g=2.0, t=1.4, Δ=[2.0], random_times=false)
    cycles = draw_cycles(Xoshiro(1), protocol, 4)
    E(method, noise) = cool!(ExactDensity(m), m, protocol, method, cycles; noise).E
    @test E(FixedPhases(0.7), GateErrors(0.01, 0.01)) ≈ E(NativeCircuit(slices=2), PulseErrors(0.01))
end
