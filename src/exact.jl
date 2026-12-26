"""
    ExactDensity(model; initial=:mixed)

Exact density matrix of the system. A cycle works on `2^(2N)` dimensions, so `N = 5` or `6` is
the limit. `initial` is `:mixed` (infinite temperature) or the two amplitudes of a product state.
"""
mutable struct ExactDensity
    ρ::Matrix{ComplexF64}
end
ExactDensity(m::Model; initial=:mixed) = ExactDensity(product_density(initial, m.N))

product_density(::Symbol, N) = Matrix{ComplexF64}(I, 2^N, 2^N) / 2^N
function product_density(amplitudes::AbstractVector, N)
    ψ = normalize(foldl(kron, fill(ComplexF64.(amplitudes), N)))
    return ψ * ψ'
end

# Here system spins come first, then the bath spins that are used, so the bath is traced out by blocks.
exact_site(N, baths) = site -> isodd(site) ? (site + 1) ÷ 2 : N + findfirst(==(site ÷ 2), baths)

exact_operator(terms, N, baths=1:N) = Matrix(assemble(relabel.(terms, exact_site(N, baths)), N + length(baths)))

"""Eigendecomposition of every group."""
prepare(::ExactDensity, ::Method, groups, N, baths=1:N) =
    [eigen(Hermitian(exact_operator(reduce(vcat, block.terms for block in group), N, baths))) for group in groups]

baths((; sites)::SiteCoupling, N) = sites
baths(::Coupling, N) = 1:N

function attach_bath!(state::ExactDensity, c::BathCoupling)
    N = Int(log2(size(state.ρ, 1)))
    state.ρ = kron(product_density(bath_states(c)[1], length(baths(c, N))), state.ρ)
    return state
end

function evolve!(state::ExactDensity, ::Method, groups, layer::Layer)
    (; values, vectors) = groups[layer.group]
    U = vectors * Diagonal(cis.(-layer.time .* values)) * vectors'
    state.ρ = U * state.ρ * U'
    return state
end

function depolarize!(state::ExactDensity, f::Real)
    ρ = state.ρ
    d = size(ρ, 1)
    for bit in (1 << q for q in 0:Int(log2(d))-1), c in 0:d-1, r in 0:d-1
        (r & bit == 0 && c & bit == 0) || continue
        a, b = ρ[r+1, c+1], ρ[r+bit+1, c+bit+1]
        ρ[r+1, c+1], ρ[r+bit+1, c+bit+1] = (a + b + f * (a - b)) / 2, (a + b - f * (a - b)) / 2
        ρ[r+bit+1, c+1] *= f
        ρ[r+1, c+bit+1] *= f
    end
    return state
end

function apply_channel!(state::ExactDensity, (; operators)::KrausChannel)
    for k in 1:Int(log2(size(state.ρ, 1)))
        state.ρ = sum(on_spin(K, on_spin(K, state.ρ, k)', k)' for K in operators)
    end
    return state
end
"""`K` on spin `k` of the rows of `ρ`, counted from the fastest index."""
function on_spin(K, ρ, k)
    d = size(ρ, 1)
    X = reshape(ρ, 2^(k - 1), 2, :)
    Y = similar(X)
    @views for a in 1:2
        Y[:, a, :] .= K[a, 1] .* X[:, 1, :] .+ K[a, 2] .* X[:, 2, :]
    end
    return reshape(Y, d, d)
end
"""`Y` exchanges the two states of a bath spin, whether the field of the bath is `X` or `Z`."""
function excite_bath!(state::ExactDensity, c::BathCoupling, (; reset)::KrausErrors)
    iszero(reset) && return state
    d = size(state.ρ, 1)
    spins, bath_spins = Int.(log2.((d, bath_dimension(c, d))))
    for k in spins-bath_spins+1:spins
        flipped = on_spin(PAULI_Y, on_spin(PAULI_Y, state.ρ, k)', k)'
        state.ρ = (1 - reset) * state.ρ + reset * flipped
    end
    return state
end

"""Partial trace that leaves a system of dimension `d`."""
trace_bath(ρ, d) = sum(ρ[b+1:b+d, b+1:b+d] for b in 0:d:size(ρ, 1)-1)

bath_dimension((; sites)::SiteCoupling, dimension) = 2^length(sites)
bath_dimension(::Coupling, dimension) = isqrt(dimension)

function reset_bath!(state::ExactDensity, c::BathCoupling)
    ρ = trace_bath(state.ρ, size(state.ρ, 1) ÷ bath_dimension(c, size(state.ρ, 1)))
    state.ρ = (ρ + ρ') / 2tr(ρ)
    return state
end

"""Exact states hold only the system between cycles."""
prepare_bath!(state::ExactDensity, ::BathCoupling) = state

system_operator(state::ExactDensity, m::Model) = assemble(H_S(m), m.N)
expectation(state::ExactDensity, H) = real(tr(H * state.ρ))
bond_dimension(::ExactDensity) = 0
