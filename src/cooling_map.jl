"""A map of density matrices of `N` system spins."""
abstract type SystemMap end

"""
    CoolingMap(model, protocol, method=TDVP(); noise=Noiseless(), nodes=24)

One cycle as an exact map `ℰ(ρ_S)` on the system density matrix, averaged over everything that is random in the protocol. Its fixed
point is the mean state after many cycles, so no random sequences are sampled. If the protocol takes its couplings in turn,
the map applies all of them once. The average over a random `t_m` uses `nodes` Gauss-Legendre points, except for
`Protocol` with `TDVP()` and no noise, where it is exact, like the time alone without noise. Limited to about `N = 5` by matrices of dimension `2^(2N)`.
With noise the bath takes part in the density matrix, which is much slower: use `N = 3` or `4`.
"""
struct CoolingMap{M,R} <: SystemMap
    N::Int
    sequence::Vector{Vector{M}}       # maps with weights, for every coupling in turn
    rest::R                           # after every element of the sequence
end
function (ℰ::CoolingMap)(ρ::AbstractMatrix)
    for maps in ℰ.sequence
        ρ = ℰ.rest(sum(map -> map.weight * map(ρ), maps) / sum(map -> map.weight, maps))
    end
    return ρ
end

CoolingMap(m::Model, p::Protocol, method::Method=TDVP(); noise::Noise=Noiseless(), nodes::Int=24) =
    CoolingMap(m.N, average(m, p, method, noise, nodes), identity)
CoolingMap(m::Model, p::ModulatedProtocol, method::Method=TDVP(); noise::Noise=Noiseless(), nodes::Int=24) =
    CoolingMap(m.N, average(m, p, method, noise, nodes), rest(m, p, method, noise))

average(m, p, method, noise, nodes) = weighted_maps(m, p, method, noise, mean_cycles(p; nodes))
average(m, p::ModulatedProtocol, method, noise::Noiseless, nodes) =       # the rest follows exactly
    weighted_maps(m, p, method, noise, mean_cycles(p; nodes, t_R=0.0))
function weighted_maps(m, p, method, noise, cycles)
    circuit = circuits(ExactDensity(m), m, p, method, noise)
    return [[one_cycle(noise, m.N, bath(p), method, circuit(cycle)..., w) for (cycle, w) in element] for element in cycles]
end

"""Evolution of `|s⟩ ⊗ |Ω⟩` in one cycle, with its weight in the average."""
struct WeightedIsometry
    weight::Float64
    W::Matrix{ComplexF64}          # (system, bath) × system
end
attach_Ω(N, c::BathCoupling) = kron(foldl(kron, fill(bath_states(c)[1], length(baths(c, N)))), Matrix{ComplexF64}(I, 2^N, 2^N))
function one_cycle(::Noiseless, N, c, method, generators, schedule, weight)
    W = attach_Ω(N, c)
    for layer in schedule
        (; values, vectors) = generators[layer.group]
        W = vectors * (cis.(-layer.time .* values) .* (vectors' * W))
    end
    return WeightedIsometry(weight, W)
end
function (map::WeightedIsometry)(ρ)
    d = size(ρ, 1)
    # Reorder (system, bath) × s to system × (bath, s), so that the product traces over the bath.
    return reshape(map.W * ρ, d, :) * reshape(map.W, d, :)'
end

"""A cycle with noise, which acts on the density matrix of system and bath."""
struct NoisyCycle{C,E,M,G,L}
    weight::Float64
    bath::C
    noise::E
    method::M
    generators::G
    schedule::L
end
one_cycle(noise::Noise, N, c, method, generators, schedule, weight) = NoisyCycle(weight, c, noise, method, generators, schedule)
function (map::NoisyCycle)(ρ)
    state = attach_bath!(ExactDensity(Matrix{ComplexF64}(ρ)), map.bath)
    excite_bath!(state, map.bath, map.noise)
    apply_schedule!(state, map.method, map.generators, map.schedule)
    return trace_bath(state.ρ, size(ρ, 1))
end

"""Exact average over `t_m`, in the eigenbasis of the full Hamiltonian."""
struct AveragedEvolution
    weight::Float64
    modes::Matrix{ComplexF64}      # (system, bath) × eigenstate
    attached::Matrix{ComplexF64}   # overlap of the eigenstates with |s⟩ ⊗ |Ω⟩
    phases::Matrix{ComplexF64}     # mean of exp(-i(E - E')t_m)
end
function average(m, p::Protocol, ::TDVP, ::Noiseless, nodes)
    (; V_SB, g, t, random_times) = p
    return [map(p.Δ) do Δ
        F = eigen(Hermitian(exact_operator(H_SB(m, V_SB, g, Δ), m.N)))
        phases = [cis(-ω * t) * (random_times ? sinc(ω * t / π) : 1.0) for ω in F.values .- F.values']
        AveragedEvolution(1.0, F.vectors, F.vectors' * attach_Ω(m.N, V_SB), phases)
    end]
end
function (map::AveragedEvolution)(ρ)
    X = map.modes * (map.phases .* (map.attached * ρ * map.attached'))
    d = size(ρ, 1)
    return reshape(X, d, :) * reshape(map.modes, d, :)'     # trace over the bath
end

"""Evolution of the system alone, averaged over `t_R`."""
struct Rest
    basis::Matrix{ComplexF64}
    decay::Matrix{ComplexF64}      # `rest_average` of λ_i - λ_j
end
(rest::Rest)(ρ) = rest.basis * (rest.decay .* (rest.basis' * ρ * rest.basis)) * rest.basis'
function rest(m, p::ModulatedProtocol, method, ::Noiseless)
    (; values, vectors) = system_spectrum(method, m)
    return Rest(vectors, rest_average.(Ref(method), Ref(p), values .- values'))
end
function rest(m, p::ModulatedProtocol, method, ::Noise)            # a fixed time alone is part of the noisy cycle
    p.random_t_R && throw(ArgumentError("no exact map for a random time alone with noise"))
    return identity
end

"""Energies and eigenstates of the system alone. For a kicked chain these are the quasi-energies of one period."""
system_spectrum(::Method, m::Model) = eigen(Hermitian(Matrix(assemble(H_S(m), m.N))))
function system_spectrum(method::Kicked, m::Model)
    generators = [Hermitian(Matrix(assemble(reduce(vcat, block.terms for block in group), m.N))) for group in split_system(method, H_S(m), m.N)]
    U = foldl((U, layer) -> cis(-layer.time * generators[layer.group]) * U, before(method, method.T); init=Matrix{ComplexF64}(I, 2^m.N, 2^m.N))
    (; values, vectors) = schur(U)           # orthogonal eigenvectors, also for degenerate quasi-energies
    return (; values=-angle.(values) ./ method.T, vectors)
end

"""
    steady_state(ℰ; tol=1e-10) -> (; ρ, α)

Steady state `ℰ(ρ) = ρ` and cooling rate per cycle `α = -log|λ₂|`. Throws if it is not unique,
for example when `V_SB` conserves a parity.
"""
function steady_state(ℰ::SystemMap; tol::Real=1e-10)
    d = 2^ℰ.N
    start = Matrix{ComplexF64}(I, d, d) / d          # overlaps every symmetry sector
    start[1, :] .+= 0.1 / d
    start[:, 1] .+= 0.1 / d
    values, vectors, info = eigsolve(ℰ, start, 2, :LM; tol, krylovdim=40, maxiter=200)
    info.converged >= 2 || error("the steady state did not converge")
    1 - abs(values[2]) > 1e-8 || throw(ArgumentError("the steady state is not unique (|λ₂| = $(abs(values[2])))"))
    ρ = vectors[1] / tr(vectors[1])
    return (; ρ=(ρ + ρ') / 2, α=-log(abs(values[2])))
end

# ---------------------------------------------------------------------------- Lindblad equation

"""The jump operator `K = Σ_ij f̂(λ_i - λ_j + Δ) |i⟩⟨i|A|j⟩⟨j|` of the Pauli operator `A` on site `i`."""
function jump_operator(m::Model, A::String, i::Integer, f::Filter; Δ::Real=0.0)
    (; values, vectors) = eigen(Hermitian(Matrix(assemble(H_S(m), m.N))))
    A_i = assemble([OperatorTerm(1.0, i => A)], m.N)
    return vectors * (transform.(Ref(f), values .- values' .+ Δ) .* (vectors' * A_i * vectors)) * vectors'
end

"""`dρ/dt = -i[H_S, ρ] + Σ_a (K_a ρ K_a† - {K_a†K_a, ρ}/2)`, integrated from `ρ` over the time `t`."""
function lindblad(m::Model, jumps, ρ, t)
    H_eff = -im * Matrix(assemble(H_S(m), m.N)) - sum(K' * K for K in jumps) / 2
    generator(ρ) = (X = H_eff * ρ; X + X' + sum(K * ρ * K' for K in jumps))
    ρ_t, info = exponentiate(generator, t, Matrix{ComplexF64}(ρ); tol=1e-10, ishermitian=false, krylovdim=30)
    info.converged == 1 || error("the integration of the Lindblad equation did not converge")
    return (ρ_t + ρ_t') / 2
end
