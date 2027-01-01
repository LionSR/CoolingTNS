# Tensor-network states on the chain [s_1, b_1, s_2, b_2, …]. The bath stays in the chain: a
# reset replaces its tensors in place. The three types differ in the extra leg of a tensor.
#
#   Trajectory         |ψ⟩         none                    reset: measure the bath
#   PurifiedDensity    ρ = X X†    Kraus leg               reset: move the bath spin to the Kraus leg
#   DensityOperator    ρ           conjugate (bra) leg     reset: trace

"""
Bond truncation (discarded weight `cutoff`, at most `maxdim`) and largest Kraus dimension. For a
`DensityOperator` the error of `ρ` itself is about `√cutoff`, so it needs a much smaller cutoff.
"""
Base.@kwdef struct Truncation
    cutoff::Float64 = 1e-9
    maxdim::Int = 64
    kraus::Int = 32
end

abstract type NetworkState end

"""One quantum trajectory. Average over many for the density matrix."""
mutable struct Trajectory <: NetworkState
    sites::Vector{Index{Int}}
    chain::MPS
    truncation::Truncation
    rng::AbstractRNG
end
"""Locally purified density operator (MPDO), positive by construction."""
mutable struct PurifiedDensity <: NetworkState
    sites::Vector{Index{Int}}
    chain::MPO
    truncation::Truncation
end
"""Density operator as an MPO, with row index `s'` and column index `s`."""
mutable struct DensityOperator <: NetworkState
    sites::Vector{Index{Int}}
    chain::MPO
    truncation::Truncation
end

"""
    Trajectory(model; initial=:mixed, truncation=Truncation(), rng)
    PurifiedDensity(model; initial=:mixed, truncation=Truncation())
    DensityOperator(model; initial=:mixed, truncation=Truncation(cutoff=1e-14))

`initial` is `:mixed` or the two amplitudes of a product state. A mixed trajectory starts from a
random basis state.
"""
function Trajectory(m::Model; initial=:mixed, truncation=Truncation(), rng=Random.default_rng())
    sites = siteinds("S=1/2", 2m.N)
    tensors = [isodd(j) ? itensor(ComplexF64.(sample_site(rng, initial)), sites[j]) : up(sites[j]) for j in 1:2m.N]
    return Trajectory(sites, MPS(product_links(tensors)), truncation, rng)
end
function PurifiedDensity(m::Model; initial=:mixed, truncation=Truncation())
    sites = siteinds("S=1/2", 2m.N)
    tensors = [isodd(j) ? purified_site(initial, sites[j]) : up(sites[j]) for j in 1:2m.N]
    return PurifiedDensity(sites, MPO(product_links(tensors)), truncation)
end
function DensityOperator(m::Model; initial=:mixed, truncation=Truncation(cutoff=1e-14))
    sites = siteinds("S=1/2", 2m.N)
    tensors = [isodd(j) ? itensor(product_density(initial, 1), sites[j]', sites[j]) : pure(up(sites[j])) for j in 1:2m.N]
    return DensityOperator(sites, MPO(product_links(tensors)), truncation)
end

up(s) = itensor(ComplexF64[1, 0], s)
pure(ψ) = ψ' * dag(ψ)
sample_site(rng, ::Symbol) = rand(rng, ([1, 0], [0, 1]))
sample_site(_, amplitudes::AbstractVector) = normalize(amplitudes)
purified_site(::Symbol, s) = itensor(Matrix{ComplexF64}(I, 2, 2) / √2, s, Index(2, "Kraus"))
purified_site(amplitudes::AbstractVector, s) = itensor(ComplexF64.(normalize(amplitudes)), s)

"""Join tensors by links of dimension 1."""
function product_links(tensors)
    tensors = copy(tensors)
    for j in 1:length(tensors)-1
        link = Index(1, "Link,l=$j")
        tensors[j] *= onehot(link => 1)
        tensors[j+1] *= onehot(link => 1)
    end
    return tensors
end

bond_dimension(state::NetworkState) = maxlinkdim(state.chain)

# ---------------------------------------------------------------------------- evolution

prepare(state::NetworkState, ::TDVP, groups, _) = assemble(only(only(groups)).terms, state.sites)

function evolve!(state::NetworkState, method::TDVP, H::MPO, layer::Layer)
    (; cutoff, maxdim) = state.truncation
    ϕ, generators, restore = tdvp_problem(state, H)
    ϕ = expand_basis(generators, ϕ, state.truncation)
    # Lanczos with a convergence check after every vector: ITensorMPS otherwise always builds 30.
    ϕ = tdvp(length(generators) == 1 ? only(generators) : generators, -im * layer.time, ϕ;
             nsteps=steps(layer.time, method.tau), nsite=2, cutoff, maxdim, outputlevel=0,
             updater_kwargs=(; ishermitian=true, eager=true))
    state.chain = restore(ϕ)
    return state
end

"""
The chain as a plain MPS, the operators that generate its evolution, and the map back. TDVP
contracts every leg of a tensor with the MPO, so a leg that does not evolve gets an identity.
"""
tdvp_problem(state::Trajectory, H::MPO) = state.chain, [H], identity
function tdvp_problem(state::PurifiedDensity, H::MPO)
    kraus = [filter(!=(s), collect(siteinds(state.chain, j))) for (j, s) in enumerate(state.sites)]
    return MPS(collect(state.chain)), [with_identities(H, kraus)], ϕ -> MPO(collect(ϕ))
end
function tdvp_problem(state::DensityOperator, H::MPO)
    # Vectorized ρ with ket leg s and bra leg c: H acts on s and -Hᵀ on c.
    (; sites, chain) = state
    bras = sim.(sites)
    pairs = collect(enumerate(zip(sites, bras)))
    vector = MPS([replaceinds(chain[j], [s', s], [s, c]) for (j, (s, c)) in pairs])
    transposed = [(j == 1 ? -1 : 1) * replaceinds(H[j], [s', s], [c, c']) for (j, (s, c)) in pairs]
    generators = [with_identities(H, [[c] for c in bras]), with_identities(MPO(transposed), [[s] for s in sites])]
    return vector, generators, ϕ -> MPO([replaceinds(ϕ[j], [s, c], [s', s]) for (j, (s, c)) in pairs])
end
with_identities(H::MPO, legs) = MPO([foldl((T, k) -> T * dense(delta(k', k)), legs[j]; init=H[j]) for j in eachindex(legs)])

"""
Add the directions `Hϕ` to the bond spaces without changing the state. Two-site TDVP cannot leave a
product state along `Z_{s_i} Z_{s_{i+1}}` on its own, because the bath spin sits in between. The
expansion keeps its own cutoff: near machine precision it would add directions that are not
orthogonal to the state.
"""
function expand_basis(generators, ϕ, (; maxdim)::Truncation)
    room = max(1, maxdim - maxlinkdim(ϕ))
    references = [normalize(apply(G, ϕ; cutoff=1e-10, maxdim=room)) for G in generators]
    return expand(ϕ, references; alg="orthogonalize", cutoff=1e-10)
end

# ---------------------------------------------------------------------------- bath reset

"""Discard the bath spins and put them back in the ground state of their field."""
function reset_bath!(state::Trajectory, c::BathCoupling, bits=nothing)
    # Measure in the eigenbasis of the bath field, from right to left with the centre on the bath spin.
    outcomes = [itensor(ComplexF64.(v), state.sites[1]) for v in bath_states(c)]
    for j in length(state.sites):-2:2
        orthogonalize!(state.chain, j)
        results = [state.chain[j] * dag(replaceinds(v, state.sites[1] => state.sites[j])) for v in outcomes]
        weights = abs2.(norm.(results))
        k = rand(state.rng) * sum(weights) < weights[1] ? 1 : 2
        isnothing(bits) || (bits[j ÷ 2] = k == 2)
        state.chain[j] = results[k] / √weights[k] * spin_Ω(c, state.sites[j])
    end
    return compress!(state)
end
function reset_bath!(state::PurifiedDensity, c::BathCoupling)
    for j in 2:2:length(state.sites)
        s = state.sites[j]
        state.chain[j] = replaceinds(state.chain[j], s => Index(2, "Kraus")) * spin_Ω(c, s)
    end
    return compress!(state)
end
spin_Ω(c::BathCoupling, s) = itensor(ComplexF64.(bath_states(c)[1]), s)

"""The bath stays in the chain: it is prepared once, and after that every reset leaves it cold."""
prepare_bath!(state::NetworkState, c::BathCoupling) = reset_bath!(state, c)
attach_bath!(state::NetworkState, ::BathCoupling) = state

function compress!(state::Trajectory)
    (; cutoff, maxdim) = state.truncation
    truncate!(state.chain; cutoff, maxdim)
    normalize!(state.chain)
    return state
end
function compress!(state::PurifiedDensity)
    (; cutoff, maxdim) = state.truncation
    chain = SiteArrays(state)
    truncate_kraus!(chain, state.truncation)
    store!(state, chain)
    truncate!(state.chain; cutoff, maxdim)
    normalize!(state.chain)
    return state
end

# ---------------------------------------------------------------------------- expectation values

system_operator(state::NetworkState, m::Model) = assemble(relabel.(H_S(m), system_site), state.sites)
expectation(state::Trajectory, H::MPO) = real(inner(state.chain', H, state.chain))
function expectation(state::PurifiedDensity, H::MPO)
    X, (lifted,), _ = tdvp_problem(state, H)
    return real(inner(X', lifted, X))
end
expectation(state::DensityOperator, H::MPO) =
    real(scalar(prod(state.chain[j] * swapprime(H[j], 0 => 1) for j in eachindex(state.sites))))
