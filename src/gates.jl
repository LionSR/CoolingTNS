# Gate evolution of tensor-network states on plain arrays. The matrices have a few dozen rows, where
# general tensor code spends its time on index bookkeeping, so a cycle converts the chain once.
#
# A site is an array (left, spin, passive, right). The passive leg is the Kraus leg of an MPDO and has dimension 1
# otherwise. The spin leg of an MPO holds the components of ρ along 1, X, Y, Z (divided by √2, so that the basis is
# orthonormal). They are real, a gate is a real orthogonal matrix, and a depolarizing channel only shrinks three of them.
# All sites except the centre are isometries. `centre = 0` means that no site is one, after a channel that is not unitary.
#
# A gate on the system spins s_i and s_{i+1} would have the bath spin b_i in between, and two splits of a large tensor. Instead
# the spins of a cell exchange their places, so that every split is one of two neighbouring sites. `swapped[i]` tells that
# cell i is (b_i, s_i).

mutable struct SiteArrays{T}
    A::Vector{Array{T,4}}
    centre::Int
    swapped::Vector{Bool}
end
SiteArrays(A, centre) = SiteArrays(A, centre, fill(false, length(A) ÷ 2))
"""Place of a spin of the chain `s_1, b_1, s_2, b_2, …`."""
place(chain::SiteArrays, site) = chain.swapped[(site+1)÷2] ? (isodd(site) ? site + 1 : site - 1) : site

"""Eigendecomposition of a block Hamiltonian on the spins it acts on. Its exponential is needed at a new time in every cycle."""
struct BlockGate
    sites::Vector{Int}
    spectrum::Eigen{ComplexF64,Float64,Matrix{ComplexF64},Vector{Float64}}
end
function BlockGate(block::Block)
    sites = is_bond(block) ? [first(block.sites), last(block.sites)] : collect(block.sites)
    H = assemble(relabel.(block.terms, site -> findfirst(==(site), sites)), length(sites))
    return BlockGate(sites, eigen(Hermitian(Matrix{ComplexF64}(H))))
end
"""Two neighbouring system spins, and the bath spin between them idle."""
is_bond((; sites, terms)::Block) = length(sites) == 3 && isodd(first(sites)) && all(site != sites[2] for term in terms for (site, _) in term.factors)
exponential((; spectrum)::BlockGate, t) = spectrum.vectors * (cis.(-t .* spectrum.values) .* spectrum.vectors')

prepare(::NetworkState, ::TDVP, groups, _, baths) = throw(ArgumentError("tensor networks need Trotter or Kicked for a modulated coupling"))
prepare(::NetworkState, ::Method, groups, _...) = [BlockGate.(group) for group in groups]

"""Apply commuting gates in one sweep that starts at the end nearer to the centre."""
function evolve!(state::NetworkState, chain::SiteArrays, groups, layer::Layer)
    gates = sort(groups[layer.group]; by=gate -> first(gate.sites))
    all(gate -> length(gate.sites) == 1, gates) || restore_gauge!(chain)
    rightwards = 2chain.centre <= length(chain.A) + 1
    for gate in (rightwards ? gates : Iterators.reverse(gates))
        apply!(state, chain, gate, exponential(gate, layer.time), rightwards)
    end
    return chain
end
function apply!(state, chain::SiteArrays, (; sites)::BlockGate, U, rightwards)
    a, b = first(sites), last(sites)
    if a == b
        j = place(chain, a)
        chain.A[j] = act_on_spins(state, chain.A[j], U, Val(1))         # unitary: the gauge survives
    elseif isodd(a) && b == a + 1                                        # one cell, which ends up in the order (s, b)
        i = b ÷ 2
        two_site_gate!(state, chain, chain.swapped[i] ? U * SWAP : U, a, rightwards)
        chain.swapped[i] = false
    elseif sites == [a, a + 2]
        bond_gate!(state, chain, U, a, rightwards)
    else
        foreach(cell -> order_cell!(state, chain, cell, false, rightwards), (a+1)÷2:(b+1)÷2)
        move_centre!(chain, clamp(chain.centre, a, b))
        apply_gate!(state, chain, U, a, b, rightwards)
    end
end
"""Gate on the system spins `a` and `a + 2` of two neighbouring cells."""
function bond_gate!(state, chain, U, a, rightwards)
    i = (a + 1) ÷ 2
    for (cell, swapped) in (rightwards ? ((i, true), (i + 1, false)) : ((i + 1, false), (i, true)))
        order_cell!(state, chain, cell, swapped, rightwards)
    end
    two_site_gate!(state, chain, U, a + 1, rightwards)
end
# Spins that leave their Kraus legs behind need larger Kraus dimensions, so here the bath spin stays in between.
function bond_gate!(state::PurifiedDensity, chain, U, a, rightwards)
    idle_first = reshape(kron(U, I(2)), ntuple(_ -> 2, 6))
    move_centre!(chain, clamp(chain.centre, a, a + 2))
    apply_gate!(state, chain, reshape(permutedims(idle_first, (2, 1, 3, 5, 4, 6)), 8, 8), a, a + 2, rightwards)
end
const SWAP = ComplexF64[1 0 0 0; 0 0 1 0; 0 1 0 0; 0 0 0 1]
function order_cell!(state, chain, i, swapped, rightwards)
    chain.swapped[i] == swapped && return
    two_site_gate!(state, chain, SWAP, 2i - 1, rightwards)
    chain.swapped[i] = swapped
end
function two_site_gate!(state, chain, U, j, rightwards)
    move_centre!(chain, clamp(chain.centre, j, j + 1))
    apply_gate!(state, chain, U, j, j + 1, rightwards)
end
"""Order of the chain `s_1, b_1, s_2, b_2, …` and isometries around one centre."""
function restore_order!(state, chain)
    any(chain.swapped) || return restore_gauge!(chain)
    restore_gauge!(chain)
    rightwards = 2chain.centre <= length(chain.A) + 1
    cells = eachindex(chain.swapped)
    foreach(i -> order_cell!(state, chain, i, false, rightwards), rightwards ? cells : reverse(cells))
    return chain
end
function restore_gauge!(chain)
    chain.centre == 0 || return chain
    chain.centre = 1
    return move_centre!(chain, length(chain.A))
end

function apply_schedule!(state::NetworkState, ::Method, groups, schedule)
    chain = SiteArrays(state)
    foreach(step -> apply!(state, chain, groups, step), schedule)
    return store!(state, restore_order!(state, chain))
end
apply_schedule!(state::NetworkState, method::TDVP, H, schedule) =
    (foreach(step -> apply!(state, method, H, step), schedule); state)
apply!(state, chain::SiteArrays, groups, layer::Layer) = evolve!(state, chain, groups, layer)
apply!(state, chain::SiteArrays, groups, channel::Channel) = depolarize!(state, chain, channel.f)

function apply_gate!(state, chain, U, a, b, rightwards)
    (; A) = chain
    Q_a, A[a] = split_passive_left(state, A[a])
    Q_b, A[b] = split_passive_right(state, A[b])
    θ = act_on_spins(state, contract_sites(view(A, a:b)), U, Val(b - a + 1))
    if rightwards
        for j in a:b-1
            _, s, x, _ = size(A[j])
            l = size(θ, 1)
            V, rest = truncated_split(reshape(θ, l * s * x, :), state.truncation)
            A[j] = reshape(V, l, s, x, :)
            θ = reshape(rest, size(rest, 1), :)
        end
        A[b] = reshape(θ, size(θ, 1), size(A[b], 2), size(A[b], 3), :)
    else
        r = size(A[b], 4)
        for j in b:-1:a+1
            _, s, x, _ = size(A[j])
            V, rest = truncated_split(permutedims(reshape(θ, :, s * x * r)), state.truncation)
            A[j] = reshape(permutedims(V), :, s, x, r)
            θ = permutedims(rest)
            r = size(rest, 1)
        end
        A[a] = reshape(θ, :, size(A[a], 2), size(A[a], 3), r)
    end
    A[a], A[b] = join_left(Q_a, A[a]), join_right(A[b], Q_b)
    chain.centre = rightwards ? b : a
    return chain
end

function contract_sites(A)
    θ = A[1]
    for B in Iterators.drop(A, 1)
        θ = reshape(θ, :, size(B, 1)) * reshape(B, size(B, 1), :)
    end
    dims = reduce((d, B) -> (d..., size(B, 2), size(B, 3)), A; init=())
    return reshape(θ, size(first(A), 1), dims..., size(last(A), 4))
end

"""Apply `U` to the spins of `θ`, an array (left, spin, passive, spin, passive, …, right)."""
function act_on_spins(state, θ, U, ::Val{m}) where {m}
    spins = ntuple(i -> 2i, Val(m))
    passive = ntuple(i -> 2i + 1, Val(m))
    return multiply(U, θ, spins, (1, passive..., 2m + 2))
end
function act_on_spins(::DensityOperator, θ, U, ::Val{m}) where {m}
    components = reshape(θ, size(θ, 1), 4^m, :)
    result = similar(components)
    transposed = Matrix{eltype(θ)}(transpose(on_components(U, PAULI_BASIS[m])))
    for r in axes(components, 3)
        @views mul!(result[:, :, r], components[:, :, r], transposed)
    end
    return reshape(result, size(θ))
end
"""The matrix `Tr(σ_μ U σ_ν U†)` of `ρ → UρU†`, with the orthonormal operators `σ_ν` as columns of `basis`."""
function on_components(U, basis)
    d = size(U, 1)
    evolved = similar(basis)
    for (column, σ) in zip(eachcol(evolved), eachcol(basis))
        column .= vec(U * reshape(σ, d, d) * U')
    end
    return real(basis' * evolved)
end

function multiply(U, θ, legs, others)
    order = (legs..., others...)
    ordered = permutedims(θ, order)
    return permutedims(reshape(U * reshape(ordered, size(U, 2), :), size(ordered)), invperm(order))
end

"""
Isometry `V` and rest `V'M` of `M ≈ V (V'M)`, with the discarded weight below `cutoff` or at most `maxdim` columns.
QR decompositions first reduce `M`, so that the expensive exact decomposition sees a small matrix or none.
"""
function truncated_split(M, truncation::Truncation)
    (; cutoff, maxdim) = truncation
    if size(M, 1) > size(M, 2)
        Q, R = qr(M)
        V, rest = truncated_split(R, truncation)
        return Q * [V; zeros(eltype(V), size(M, 1) - size(V, 1), size(V, 2))], rest
    end
    size(M, 1) > maxdim || return exact_split(M, truncation)
    Q, rest = dominant_subspace(M, maxdim)
    weight = sum(abs2, M)
    weight - sum(abs2, rest) > cutoff * weight && return Q, rest      # the bond needs all of maxdim
    V, rest = exact_split(rest, truncation)
    return Q * V, rest
end

"""
Nearly optimal `D`-dimensional isometry `Q` and `Q'M` from QR decompositions, as in arXiv:2212.09782. It starts from `D`
rows of `M`. On matrices of cooling runs the second iteration brings the discarded weight within 2 % of the
optimum. With one iteration it is up to four times too large.
"""
function dominant_subspace(M, D)
    start = M[round.(Int, range(1, size(M, 1); length=D)), :]
    Q = Matrix(qr!(M * start').Q)
    Q = Matrix(qr!(M * (Q' * M)').Q)
    return Q, Q' * M
end

"""
The optimal split. The Gram matrix is faster than an SVD but resolves weights only down to machine precision.
"""
function exact_split(M, (; cutoff, maxdim)::Truncation)
    if cutoff > 1e-12
        weights, V = eigen!(Hermitian(M * M'); alg=LinearAlgebra.DivideAndConquer())
        reverse!(weights)
        V = V[:, end:-1:1]
    else
        V, S, _ = svd(M)
        weights = abs2.(S)
    end
    V = V[:, 1:number_kept(weights, cutoff, maxdim)]
    return V, V' * M
end

function number_kept(weights, cutoff, maxdim)
    allowed = cutoff * sum(weights)
    k, discarded = length(weights), 0.0
    while k > 1 && (k > maxdim || discarded + weights[k] <= allowed)
        discarded += weights[k]
        k -= 1
    end
    return k
end

function move_centre!(chain::SiteArrays, target)
    (; A) = chain
    while chain.centre < target
        j = chain.centre
        l, s, x, r = size(A[j])
        F = qr(reshape(A[j], :, r))
        A[j] = reshape(Matrix(F.Q), l, s, x, :)
        A[j+1] = reshape(F.R * reshape(A[j+1], r, :), size(F.R, 1), size(A[j+1])[2:4]...)
        chain.centre += 1
    end
    while chain.centre > target
        j = chain.centre
        l, s, x, r = size(A[j])
        F = lq(reshape(A[j], l, :))
        A[j] = reshape(Matrix(F.Q), :, s, x, r)
        A[j-1] = reshape(reshape(A[j-1], :, l) * F.L, size(A[j-1])[1:3]..., size(F.L, 2))
        chain.centre -= 1
    end
    return chain
end

# Merging sites under a gate would multiply their Kraus legs. Splitting the legs of the two outer
# sites off first leaves only the Kraus leg of the middle site in the product.
split_passive_left(::NetworkState, A) = nothing, A
split_passive_right(::NetworkState, A) = nothing, A
join_left(::Nothing, A) = A
join_right(A, ::Nothing) = A
function split_passive_left(::PurifiedDensity, A)
    l, s, x, r = size(A)
    F = qr(reshape(permutedims(A, (1, 3, 2, 4)), l * x, s * r))
    return reshape(Matrix(F.Q), l, x, :), reshape(F.R, :, s, 1, r)
end
function split_passive_right(::PurifiedDensity, A)
    l, s, x, r = size(A)
    F = lq(reshape(A, l * s, x * r))
    return reshape(Matrix(F.Q), :, x, r), reshape(F.L, l, s, 1, :)
end
function join_left(Q::Array, A)
    l, x, q = size(Q)
    _, s, _, r = size(A)
    return permutedims(reshape(reshape(Q, l * x, q) * reshape(A, q, s * r), l, x, s, r), (1, 3, 2, 4))
end
function join_right(A, Q::Array)
    q, x, r = size(Q)
    l, s, _, _ = size(A)
    return reshape(reshape(A, l * s, q) * reshape(Q, q, x * r), l, s, x, r)
end

# ---------------------------------------------------------------------------- noise

const PAULI_COMPONENTS = (ComplexF64[1 0; 0 1], PAULIS...) ./ √2
"""Products of these operators on one, two and three spins as columns, with the first spin running fastest."""
const PAULI_BASIS = Tuple(reduce(hcat, [vec(foldl(kron, reverse(σ))) for σ in vec(collect(Iterators.product(ntuple(_ -> PAULI_COMPONENTS, m)...)))]) for m in 1:3)

function depolarize!(state::NetworkState, f::Real)
    chain = SiteArrays(state)
    depolarize!(state, chain, f)
    return store!(state, restore_gauge!(chain))
end

# A random Pauli operator with state-independent probability: no norms, no larger bonds, no moved centre.
function depolarize!(state::Trajectory, (; A)::SiteArrays, f::Real)
    for j in eachindex(A)
        rand(state.rng) < 3 * (1 - f) / 4 || continue
        A[j] = apply_spin(rand(state.rng, PAULIS), A[j])
    end
end
# The Kraus operators together are an isometry, so the gauge survives until the Kraus legs are truncated.
function depolarize!(state::PurifiedDensity, chain::SiteArrays, f::Real)
    kept, flipped = √((1 + 3f) / 4), √((1 - f) / 4)
    map!(A -> cat(kept .* A, (flipped .* apply_spin(P, A) for P in PAULIS)...; dims=3), chain.A, chain.A)
    truncate_kraus!(chain, state.truncation)
end
function depolarize!(::DensityOperator, chain::SiteArrays, f::Real)
    foreach(A -> (@views A[:, 2:4, :, :] .*= f), chain.A)
    chain.centre = 0
end

function apply_spin(P, A)
    B = similar(A)
    @views for a in 1:2
        B[:, a, :, :] .= P[a, 1] .* A[:, 1, :, :] .+ P[a, 2] .* A[:, 2, :, :]
    end
    return B
end

"""
Truncate the Kraus legs. A unitary on such a leg leaves `ρ` unchanged, so splitting it from the rest of the
tensor at the orthogonality centre is optimal.
"""
function truncate_kraus!(chain::SiteArrays, (; cutoff, kraus)::Truncation)
    n = length(chain.A)
    sites = 2chain.centre <= n + 1 ? (1:n) : (n:-1:1)
    for j in sites
        move_centre!(chain, j)
        l, s, x, r = size(chain.A[j])
        M = reshape(permutedims(chain.A[j], (3, 1, 2, 4)), x, :)
        _, rest = truncated_split(M, Truncation(; cutoff, maxdim=kraus))
        chain.A[j] = permutedims(reshape(rest, :, l, s, r), (2, 3, 1, 4))
    end
    return chain
end

# ---------------------------------------------------------------------------- conversion

spin_leg(state::NetworkState, j) = state.sites[j]
spin_leg(state::DensityOperator, j) = state.sites[j]'
link_legs(chain, j) = 1 <= j < length(chain) ? [linkind(chain, j)] : Index{Int}[]

"""Tensor `j` as an array (left, spin, passive, right)."""
function site_array(state, chain, j)
    s, left, right = spin_leg(state, j), link_legs(chain, j - 1), link_legs(chain, j)
    passive = uniqueinds(chain[j], [s], left, right)
    array = Array{ComplexF64}(chain[j], left..., s, passive..., right...)
    return reshape(array, prod(dim, left; init=1), 2, prod(dim, passive; init=1), prod(dim, right; init=1))
end

function SiteArrays(state::NetworkState)
    isortho(state.chain) || orthogonalize!(state.chain, 1)
    return SiteArrays([site_array(state, state.chain, j) for j in eachindex(state.sites)], orthocenter(state.chain))
end

passive_legs(::NetworkState, j, x) = x == 1 ? Index{Int}[] : [Index(x, "Kraus")]

function store!(state::NetworkState, chain::SiteArrays)
    n = length(chain.A)
    links = [Index(size(chain.A[j], 4), "Link,l=$j") for j in 1:n-1]
    tensors = map(1:n) do j
        legs = [links[max(j, 2)-1:j-1]; spin_leg(state, j); passive_legs(state, j, size(chain.A[j], 3)); links[j:min(j, n - 1)]]
        itensor(chain.A[j], legs...)
    end
    state.chain = typeof(state.chain)(tensors, chain.centre - 1, chain.centre + 1)
    return state
end

"""The components of `ρ`. They are real in the gauge that the functions of this file keep."""
function SiteArrays(state::DensityOperator)
    components = map(eachindex(state.sites)) do j
        A = site_array(state, state.chain, j)
        l, _, _, r = size(A)
        reshape(permutedims(reshape(PAULI_BASIS[1]' * reshape(permutedims(A, (2, 3, 1, 4)), 4, :), 4, l, r), (2, 1, 3)), l, 4, 1, r)
    end
    isreal_gauge = all(A -> norm(imag(A)) <= 1e-12 * norm(A), components)
    A = isreal_gauge ? real.(components) : components
    isortho(state.chain) && return SiteArrays(A, orthocenter(state.chain))
    return move_centre!(SiteArrays(A, 1), length(A))
end
function store!(state::DensityOperator, chain::SiteArrays)
    n = length(chain.A)
    links = [Index(size(chain.A[j], 4), "Link,l=$j") for j in 1:n-1]
    tensors = map(1:n) do j
        l, _, _, r = size(chain.A[j])
        matrices = reshape(PAULI_BASIS[1] * reshape(permutedims(chain.A[j], (2, 1, 3, 4)), 4, :), 2, 2, l, r)
        itensor(matrices, state.sites[j]', state.sites[j], links[max(j, 2)-1:j-1]..., links[j:min(j, n - 1)]...)
    end
    state.chain = MPO(tensors, chain.centre - 1, chain.centre + 1)
    return state
end

"""Trace the bath spins out and put them back in the ground state of their field, then truncate all bonds and normalize."""
function reset_bath!(state::DensityOperator, c::BathCoupling)
    chain = SiteArrays(state)
    (; A) = chain
    Ω = ComplexF64.(bath_states(c)[1])
    ground = √2 .* real(PAULI_BASIS[1]' * vec(Ω * Ω'))
    for j in 2:2:length(A)
        traced = A[j][:, 1:1, :, :]
        A[j] = traced .* reshape(ground, 1, 4, 1, 1)
    end
    chain.centre = 0
    restore_gauge!(chain)
    for j in length(A):-1:2
        l, _, _, r = size(A[j])
        V, rest = truncated_split(permutedims(reshape(A[j], l, 4r)), state.truncation)
        A[j] = reshape(permutedims(V), :, 4, 1, r)
        A[j-1] = reshape(reshape(A[j-1], :, l) * transpose(rest), size(A[j-1])[1:3]..., :)
        chain.centre = j - 1
    end
    trace = foldr((B, right) -> √2 .* (B[:, 1, 1, :] * right), A; init=ones(1))
    A[1] ./= only(trace)
    return store!(state, chain)
end
