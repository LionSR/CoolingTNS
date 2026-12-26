include("common.jl")
using CoolingTNS: transform, weights, grid, mean_cycles

@testset "f̂ is the Fourier transform of f" begin
    for f in (StepFilter(4.0, 3.0), GaussianFilter(0.7), ErfFilter(5.0, 1.0, 1.0, 0.8)), ω in (-3.0, -0.5, 0.0, 1.2)
        s, ds = grid(Trotter(tau=0.02), 40.0)
        @test sum(weights(f, s, ds) .* cis.(ω .* s)) ≈ transform(f, ω) atol = 1e-6
    end
end

@testset "A weak cycle is the Lindblad equation with the jump operator K" begin
    m = Ising(3; h=-1.5)
    ρ = product_density(normalize([1.0, 0.4im]), 3)
    f = ErfFilter(8.0, 2.0, 1.0, 1.0)
    t = 14.0
    U = cis(Hermitian(t / 2 * kernel(3, H_S(m))))
    K = U * jump_operator(m, "Z", 1, f) * U'          # the cycle starts at s = -t/2
    E(ρ) = real(tr(kernel(3, H_S(m)) * ρ))
    errors = map((0.4, 0.2)) do g
        p = ModulatedProtocol(SiteCoupling("Z"; sites=[1]); g, f, t, t_R=g^2, rewind=true)
        ρ_1 = CoolingMap(m, p, TDVP(tau=0.05))(ρ)
        opnorm(ρ_1 - lindblad(m, [K], ρ, g^2)) / g^2
    end
    @test errors[2] < 0.03
    @test errors[2] < 0.35errors[1]           # the error of one cycle is of order g⁴

    # A real filter with bath frequency Δ, forward only: the same rate of energy loss from an eigenstate.
    f, Δ, g = GaussianFilter(0.6), 3.0, 0.03
    v = eigen(Hermitian(Matrix(kernel(3, H_S(m))))).vectors[:, 5]
    p = ModulatedProtocol(SiteCoupling("Y"; sites=[2]); g, f, t=16.0, Δ)
    K = jump_operator(m, "Y", 2, f; Δ)
    σ = v * v'
    loss = real(tr(kernel(3, H_S(m)) * (K * σ * K' - (K' * K * σ + σ * K' * K) / 2)))
    @test loss < -0.1
    @test (E(CoolingMap(m, p, TDVP(tau=0.05))(σ)) - E(σ)) / g^2 ≈ loss rtol = 0.01
end

@testset "Exact state, cooling map and tensor networks run the same circuit" begin
    m = Ising(3; h=-1.3)
    protocols = (ModulatedProtocol([SiteCoupling(A; sites=1:3) for A in ("Y", "Z")]; g=0.5, f=StepFilter(6.0, 4.0), Δ=3.0, t=4.0,
                                   sequential=true, t_R=0.7),
                 ModulatedProtocol(exchange(m.h; sites=[1, 3]); g=0.3, f=ErfFilter(6.0, 1.5, 0.6, 0.6), t=4.0, t_R=0.5, rewind=true))
    for p in protocols, method in (Trotter(tau=0.2), Kicked(0.1))
        cycles = draw_cycles(Xoshiro(1), p, 2)
        exact = ExactDensity(m)
        E = cool!(exact, m, p, method, cycles).E
        ℰ = CoolingMap(m, p, method)
        ρ = Matrix{ComplexF64}(I, 8, 8) / 8
        # A kicked chain rests for whole periods. With Trotter the map evolves exactly during the time alone.
        @test exact.ρ ≈ (p.sequential ? ℰ(ρ) : ℰ(ℰ(ρ))) atol = (method isa Kicked ? 1e-10 : 0.05)
        density(noise) = cool!(DensityOperator(m; truncation=Truncation(cutoff=1e-15, maxdim=64)), m, p, method, cycles; noise).E
        noise = Depolarizing(0.01)
        @test density(Noiseless()) ≈ E atol = 1e-5
        @test density(noise) ≈ cool!(ExactDensity(m), m, p, method, cycles; noise).E atol = 1e-5
        trajectories = [cool!(Trajectory(m; rng=Xoshiro(k)), m, p, method, cycles).E[end] for k in 1:200]
        @test abs(mean(trajectories) - E[end]) < 4std(trajectories) / √200
    end
end

@testset "Cooling map with noise" begin
    m = Ising(2; h=-1.3)
    ρ = product_density(normalize([1.0, 0.4]), 2)
    method = Trotter(tau=0.2)
    noises = (Depolarizing(0.05), PulseErrors(0.02), GateErrors(0.01, 0.02))
    for p in (ModulatedProtocol(SiteCoupling("Z"; sites=1:2); g=0.5, f=StepFilter(6.0, 4.0), Δ=[2.0, 3.0], t=2.0, t_R=0.4),
              ModulatedProtocol(exchange(m.h; sites=1:2); g=0.3, f=Constant(), Δ=[2.0, 3.0], t=2.0, random_times=true),
              Protocol(:ZZ; g=0.3, t=2.0, Δ=[2.0, 3.0])), noise in noises
        single(cycle) = (state = ExactDensity(m); state.ρ = copy(ρ); cool!(state, m, p, method, [cycle]; noise); state.ρ)
        cycles = only(mean_cycles(p; nodes=5))
        @test CoolingMap(m, p, method; noise, nodes=5)(ρ) ≈ sum(w * single(cycle) for (cycle, w) in cycles) / sum(last, cycles) atol = 1e-10
    end
    # Kraus operators of the depolarizing channel, and a bath that starts in the wrong state heats.
    p = ModulatedProtocol(exchange(m.h; sites=1:2); g=0.3, f=Constant(), Δ=2.5, t=2.0)
    kraus = KrausErrors(pulse=CoolingTNS.depolarizing(0.01), round=CoolingTNS.depolarizing(0.02))
    @test CoolingMap(m, p, method; noise=kraus)(ρ) ≈ CoolingMap(m, p, method; noise=GateErrors(0.01, 0.02))(ρ) atol = 1e-10
    # An inverted bath cools towards the highest state: the spectrum of H_S is symmetric.
    for sites in (1:2, [1])
        p = ModulatedProtocol(exchange(m.h; sites); g=0.3, f=Constant(), Δ=2.5, t=2.0)
        energy(reset) = real(tr(kernel(2, H_S(m)) * steady_state(CoolingMap(m, p, method; noise=KrausErrors(; reset))).ρ))
        @test energy(0.0) < -0.5
        @test energy(1.0) ≈ -energy(0.0) atol = 1e-6
    end
end

@testset "A constant coupling as filter is the protocol with constant coupling" begin
    m = Ising(3; h=-1.3)
    ρ = product_density(normalize([1.0, 0.4]), 3)
    constant = Protocol(:ZZ; g=0.3, t=2.0, Δ=[1.5, 3.0])
    p = ModulatedProtocol(SiteCoupling("Z"; sites=1:3); constant.g, f=Constant(), constant.t, constant.Δ, random_times=true)
    @test CoolingMap(m, p, Trotter(tau=0.02))(ρ) ≈ CoolingMap(m, constant)(ρ) atol = 1e-3
end

@testset "Detailed balance" begin
    # The steady state of a weak cycle with the filter of arXiv:2506.21318 is the Gibbs state.
    m = Ising(3; h=-1.0, J=0.6, hz=0.3)
    H = Matrix(kernel(3, H_S(m)))
    β, Δ = 0.8, 2.0
    gibbs = exp(-β * Hermitian(H)) / tr(exp(-β * Hermitian(H)))
    f = thermal_filter(β, Δ)
    distance(g) = opnorm(steady_state(CoolingMap(m, ModulatedProtocol([SiteCoupling(A; sites=1:3) for A in ("Y", "Z")]; g, f, Δ,
        t=8 / f.a, t_R=8 / f.a, random_t_R=true, sequential=true), TDVP(tau=0.1))).ρ - gibbs)
    d = distance.((0.4, 0.2))
    println("distance to the Gibbs state at g = 0.4, 0.2: ", d)
    @test d[2] < 0.01
    @test 2.5 < d[1] / d[2] < 6            # of order g²
end

@testset "Time alone of random length" begin
    m = Ising(3; h=-1.3)
    p = ModulatedProtocol(exchange(m.h; sites=[1, 3]); g=0.8, f=StepFilter(6.0, 3.0), Δ=3.0, t=3.0, t_R=1.5, random_t_R=true)
    ρ = product_density(normalize([1.0, 0.4]), 3)
    covariance(ρ) = (state = ExactDensity(m); state.ρ = ρ; majorana_covariance(state))
    for method in (Kicked(0.3), Trotter(tau=0.1))
        ℰ = CoolingMap(m, p, method)
        fixed(t_R) = CoolingMap(m, ModulatedProtocol(p.V; p.g, p.f, p.t, p.Δ, t_R), method)(ρ)
        # Bins of the exponential distribution. Their edges include the times where the number of periods jumps.
        edges = 0:0.05:18
        average = sum((exp(-a / p.t_R) - exp(-b / p.t_R)) * fixed((a + b) / 2) for (a, b) in zip(edges, edges[2:end]))
        println("mean over the time alone, ", method, ": ", opnorm(ℰ(ρ) - average))
        @test ℰ(ρ) ≈ average atol = (method isa Kicked ? 1e-5 : 2e-3)
        @test GaussianMap(m, p, method)(covariance(ρ)) ≈ covariance(ℰ(ρ)) atol = 1e-10
    end
end

@testset "Majorana covariance of cooling at the ends" begin
    m = Ising(4; h=-1.4)
    covariance(ρ) = (state = ExactDensity(m); state.ρ = ρ; majorana_covariance(state))
    ρ = Matrix{ComplexF64}(I, 16, 16) / 16
    for coupling in (exchange(m.h; sites=[1, 4]), SiteCoupling("Y"; sites=[1, 4]), SiteCoupling([(1.0, "Z", "Y")], [1, 4]))
        p = ModulatedProtocol(coupling; g=0.8, f=StepFilter(6.0, 3.0), Δ=3.0, t=3.0)
        exact = CoolingMap(m, p, Trotter(tau=0.1))
        gaussian = GaussianMap(m, p, Trotter(tau=0.1))
        @test power(gaussian, 3)(zeros(8, 8)) ≈ covariance(exact(exact(exact(ρ)))) atol = 1e-10
    end
    f = ErfFilter(8.0, 2.0, 0.8, 0.8)
    (; X, Y) = majorana_lindblad(m, f)
    Γ, t = zeros(8, 8), 0.7
    flow = exp(t * [X Y; zeros(8, 8) -X'])
    Γ_t = flow[1:8, 9:16] * inv(flow[9:16, 9:16])
    jumps = [jump_operator(m, A, i, f) for A in ("Z", "Y") for i in (1, 4)]
    @test Γ_t ≈ covariance(lindblad(m, jumps, ρ, t)) atol = 1e-6
end
