# Cooling of the free Ising chain on the level of the Majorana covariance Γ, for hundreds of spins and any number of
# cycles. A coupling at an end of the chain is exact, because a bath spin beyond the end needs no Jordan-Wigner string.
# In the bulk the string of A_i is left out, which is the fermionic coupling of arXiv:2503.24330 and 2506.21318.

"""One cycle as the affine map `Γ → mean_j (M_j Γ M_jᵀ + C_j)`, for every coupling in turn and followed by the mean over a random time alone."""
struct GaussianMap
    sequence::Vector{Vector{NamedTuple{(:M, :C, :weight),Tuple{Matrix{Float64},Matrix{Float64},Float64}}}}
    basis::Matrix{ComplexF64}
    decay::Union{Nothing,Matrix{ComplexF64}}
end

"""
    GaussianMap(model, protocol::ModulatedProtocol, method; nodes=24)

Map of one cycle for the free chain `model`. `ℰ(Γ)` applies it and `power(ℰ, n)` is the map of `n` cycles.
"""
function GaussianMap(m::Ising, p::ModulatedProtocol, method::Method; nodes::Int=24)
    baths = bath(p).sites
    rotations = map(modulated_groups(method, m, p)) do group
        eigen(Hermitian(im * quadratic_form(reduce(vcat, block.terms for block in group), m.N, baths)))
    end
    Γ_B = kron(Matrix(I, length(baths), length(baths)), [0.0 -1.0; 1.0 0.0])        # ⟨X_b⟩ = -1
    S, B = 1:2m.N, 2m.N+1:2(m.N+length(baths))
    t_R = p.random_t_R ? 0.0 : p.t_R
    sequence = map(mean_cycles(p; nodes, t_R)) do element
        map(element) do (cycle, weight)
            O = Matrix{Float64}(I, last(B), last(B))
            for layer in schedule(Noiseless(), method, p, cycle)
                (; values, vectors) = rotations[layer.group]
                O = real(vectors * Diagonal(cis.(-2layer.time .* values)) * vectors') * O     # exp(2Kt)
            end
            (M=O[S, S], C=O[S, B] * Γ_B * O[S, B]', weight)
        end
    end
    (; values, vectors) = eigen(Hermitian(im * majorana_hamiltonian(m, method)))
    decay = p.random_t_R ? [rest_average(method, p, 2(λ + μ)) for λ in values, μ in values] : nothing
    return GaussianMap(sequence, vectors, decay)
end

then(first, second) = (M=second.M * first.M, C=second.M * first.C * second.M' + second.C, weight=1.0)

"""`K` of terms with system spins `s_i` and the bath spins `baths`, whose Majoranas follow those of the system."""
function quadratic_form(terms, N, baths)
    position = exact_site(N, baths)
    K = zeros(2(N + length(baths)), 2(N + length(baths)))
    for (; coefficient, factors) in terms
        a, b, sign = bilinear(Val(Tuple(Symbol.(last.(factors)))), ordered(position.(first.(factors)), N)...)
        K[a, b] += sign * coefficient
    end
    return K - K'
end

# A bath spin stands before its system spin, except at the last site, where it stands after it.
ordered(p, N) = length(p) == 2 && p[2] > N ? (p, p[1] == N && N > 1) : (p, true)
bilinear(::Val{(:X,)}, p, _) = majorana(p[1], 1), majorana(p[1], 2), 1
function bilinear(::Val{names}, p, in_order) where {names}
    α, β = (name -> name == :Z ? 1 : 2).(names)
    # P_i Q_j without the string is ±(i γ_{i,ᾱ} γ_{j,β}) for i before j, with ᾱ the other Majorana.
    in_order && return majorana(p[1], 3 - α), majorana(p[2], β), α == 1 ? 1 : -1
    return majorana(p[2], 3 - β), majorana(p[1], α), β == 1 ? 1 : -1
end

function (ℰ::GaussianMap)(Γ::AbstractMatrix)
    for maps in ℰ.sequence
        Γ = sum(((; M, C, weight),) -> weight * (M * Γ * M' + C), maps) / sum(map -> map.weight, maps)
        ℰ.decay === nothing || (Γ = real(ℰ.basis * (ℰ.decay .* (ℰ.basis' * Γ * conj(ℰ.basis))) * transpose(ℰ.basis)))
    end
    return Γ
end

"""`n` cycles as one map, for a protocol without randomness."""
function power(ℰ::GaussianMap, n::Integer)
    all(==(1), length.(ℰ.sequence)) && ℰ.decay === nothing || throw(ArgumentError("a random protocol has no single map for n cycles"))
    map = foldl(then, only.(ℰ.sequence))
    result = (M=Matrix{Float64}(I, size(map.M)...), C=zero(map.C), weight=1.0)
    while n > 0
        isodd(n) && (result = then(result, map))
        map, n = then(map, map), n ÷ 2
    end
    return GaussianMap([[result]], ℰ.basis, nothing)
end

"""
    majorana_lindblad(model, f; Δ=0) -> (; X, Y)

`dΓ/dt = XΓ + ΓXᵀ + Y` for the Lindblad equation with `H_S` and the jump operators `K` of `Z` and `Y` at both ends of the
chain (arXiv:2503.15827). The gap of the Lindbladian is `-2 max Re eig(X)`, or half of it for operators of odd parity.
"""
function majorana_lindblad(m::Ising, f::Filter; Δ::Real=0.0)
    K = majorana_hamiltonian(m)
    (; values, vectors) = eigen(Hermitian(im * K))
    ζ = (vectors * Diagonal(transform.(Ref(f), -2 .* values .+ Δ)) * vectors')[[1, 2, 2m.N - 1, 2m.N], :]
    B = transpose(ζ) * conj(ζ)
    return (; X=2K - 2real(B), Y=4imag(B))
end

majorana_hamiltonian(m::Ising, ::Method) = majorana_hamiltonian(m)

"""
`K` of the Floquet Hamiltonian `H_F` of a kicked chain, `exp(-iT H_F) = exp(-iT Σ bonds) exp(-iT Σ fields)`, for mode energies
below `π/T`.
"""
function majorana_hamiltonian(m::Ising, (; T)::Kicked)
    fields, bonds = (majorana_hamiltonian(Ising(m.N; J, h, bc=m.bc)) for (J, h) in ((0.0, m.h), (m.J, 0.0)))
    K = real(log(exp(2T * bonds) * exp(2T * fields))) / 2T
    return antisymmetric(K)
end
