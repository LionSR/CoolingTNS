include("common.jl")

@testset "Trajectories average to the exact density matrix ($(nameof(typeof(method))), $noise)" for (method, noise) in
        ((Trotter(tau=0.2), Noiseless()), (TDVP(tau=0.2), Noiseless()), (Trotter(tau=0.2), PulseErrors(0.02)),
         (Trotter(tau=0.2), Depolarizing(0.1)))
    m = Ising(3)
    protocol = Protocol(:ZZ; g=0.8, t=1.0, Δ=[4.0])
    cycles = draw_cycles(Xoshiro(2), protocol, 3)
    exact = cool!(ExactDensity(m; initial=MINUS), m, protocol, method, cycles; noise).E
    M = method isa TDVP ? 60 : 200
    runs = reduce(hcat, cool!(Trajectory(m; initial=MINUS, rng=Xoshiro(k)), m, protocol, method, cycles; noise).E for k in 1:M)
    @test all(abs.(mean(runs; dims=2) .- exact) .< 4 .* std(runs; dims=2) ./ √M .+ 1e-3)
end
