include("common.jl")

@testset "Majorana covariance and mode energies" begin
    m = Ising(4)
    # A correlated state, reached by cooling, with the bath left in the chain.
    protocol = Protocol(:ZZ; g=0.7, t=0.9, Δ=[3.0])
    cycles = draw_cycles(Xoshiro(3), protocol, 2)
    states = [ExactDensity(m; initial=[1, 0.4]), PurifiedDensity(m; initial=[1, 0.4], truncation=accurate(PurifiedDensity)),
              DensityOperator(m; initial=[1, 0.4], truncation=accurate(DensityOperator))]
    foreach(s -> cool!(s, m, protocol, Trotter(tau=0.3), cycles), states)
    γ = [kernel(4, [OperatorTerm(1.0, (j => "X" for j in 1:i-1)..., i => P)]) for i in 1:4 for P in ("Z", "Y")]
    Γ = [a == b ? 0.0 : real(tr(states[1].ρ * im * γ[a] * γ[b])) for a in 1:8, b in 1:8]
    @test norm(Γ) > 1
    for state in states
        @test majorana_covariance(state) ≈ Γ atol = 1e-7
        (; E) = mode_energies(m, state)
        @test sum(E) ≈ energy(state, m) atol = 1e-7
    end
    ψ = Trajectory(m; initial=[1, 0.4], rng=Xoshiro(1))
    cool!(ψ, m, protocol, Trotter(tau=0.3), cycles)
    (; E) = mode_energies(m, ψ)
    @test sum(E) ≈ energy(ψ, m) atol = 1e-6

    θ = π / 3
    @test sort(mode_energies(Ising(6, θ; bc=:periodic); parity=-1)) ≈ sort([√(1 + sin(2θ) * cos(2π * k / 6)) for k in 0:5])

    for bc in (:open, :periodic, :antiperiodic)
        closed = Ising(4; bc)
        levels, V = eigen(Hermitian(kernel(4, H_S(closed))))
        ground = V[:, 1]
        parity = round(Int, dot(ground, reverse(ground)))
        (; E) = mode_energies(closed, ExactDensity(complex(ground * ground')); parity)
        @test sum(E) ≈ levels[1]
    end
end
