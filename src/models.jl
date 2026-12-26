# Hamiltonians as lists of operator products. ED matrices, MPOs and gates are all assembled
# from these lists, so a model is written once.

"""`coefficient × Π op_site`, with operators "X", "Y", "Z" and `n = (1 - Z)/2`, written "ProjDn"."""
struct OperatorTerm
    coefficient::Float64
    factors::Vector{Pair{Int,String}}   # site => operator
end
OperatorTerm(coefficient::Real, factors::Pair{Int,String}...) = OperatorTerm(coefficient, collect(factors))

sites_of(term::OperatorTerm) = first.(term.factors)
relabel(term::OperatorTerm, site_of) =
    OperatorTerm(term.coefficient, [site_of(site) => name for (site, name) in term.factors])

# ---------------------------------------------------------------------------- models

abstract type Model end

"""
`H_S = J Σ Z_i Z_{i+1} + h Σ X_i + hz Σ Z_i`; `bc` is `:open`, `:periodic` or `:antiperiodic`.
`Ising(N, θ)` is the family of arXiv:2503.24330, `J = cos(θ)/2` and `h = sin(θ)/2`, with the mode energies
`ϵ_k = √(1 + sin2θ cos(2πk/N))` of the closed chain.
"""
struct Ising <: Model
    N::Int
    J::Float64
    h::Float64
    hz::Float64
    bc::Symbol
end
Ising(N; J=1.0, h=-2.0, hz=0.0, bc=:open) = Ising(N, J, h, hz, bc)
Ising(N, θ; hz=0.0, bc=:open) = Ising(N, cos(θ) / 2, sin(θ) / 2, hz, bc)

"""`H_S = J Σ n_i n_{i+1} + h Σ X_i`, the target of the native Rydberg gate."""
struct ProjectorIsing <: Model
    N::Int
    J::Float64
    h::Float64
end
ProjectorIsing(N; J=1.0, h=3.4) = ProjectorIsing(N, J, h)

"""`H_S = (Ω/2) Σ X_i - Δ Σ n_i + V Σ_{i<j} n_i n_j / |i-j|^6`."""
struct RydbergChain <: Model
    N::Int
    Ω::Float64
    Δ::Float64
    V::Float64
end
RydbergChain(N; Ω, Δ, V) = RydbergChain(N, Ω, Δ, V)

"""Sign of the closing bond `Z_N Z_1`."""
boundary_sign(bc::Symbol) = (open=0, periodic=1, antiperiodic=-1)[bc]

"""Terms of `H_S` on sites `1:N`."""
function H_S(m::Ising)
    terms = [OperatorTerm(m.J, i => "Z", i + 1 => "Z") for i in 1:m.N-1]
    push!(terms, OperatorTerm(boundary_sign(m.bc) * m.J, 1 => "Z", m.N => "Z"))
    append!(terms, OperatorTerm(m.h, i => "X") for i in 1:m.N)
    append!(terms, OperatorTerm(m.hz, i => "Z") for i in 1:m.N)
    return filter(!iszero ∘ (term -> term.coefficient), terms)
end
H_S(m::ProjectorIsing) =
    [[OperatorTerm(m.J, i => "ProjDn", i + 1 => "ProjDn") for i in 1:m.N-1];
     [OperatorTerm(m.h, i => "X") for i in 1:m.N]]
H_S(m::RydbergChain) =
    [[OperatorTerm(m.V / (j - i)^6, i => "ProjDn", j => "ProjDn") for i in 1:m.N-1 for j in i+1:m.N];
     [OperatorTerm(m.Ω / 2, i => "X") for i in 1:m.N];
     [OperatorTerm(-m.Δ, i => "ProjDn") for i in 1:m.N]]

# ---------------------------------------------------------------------------- bath

"""Coupling of the system to one bath spin per site."""
abstract type BathCoupling end

"""
    Coupling(name)

One bath spin per system spin, `V_SB = g Σ A_{s_i} B_{b_i}` and `H_B = (Δ/2) Σ F_{b_i}`. The names are
`:XX`, `:YY`, `:ZZ` and `:NN` (`n_s n_b`). The field `F` does not commute with `B`.
"""
struct Coupling <: BathCoupling
    system::String
    bath::String
    field::String
end
Coupling(name::Symbol) = Coupling((XX=("X", "X", "Z"), YY=("Y", "Y", "Z"), ZZ=("Z", "Z", "X"),
                                   NN=("ProjDn", "ProjDn", "X"))[name]...)

bath_field(c::Coupling) = c.field

"""
    SiteCoupling(A; sites)
    SiteCoupling(terms, sites)

`V = Σ_i A_{s_i} Z_{b_i}` for the Pauli operator `A`, or `Σ_i Σ_(w,A,B) w A_{s_i} B_{b_i}`, on the listed sites. The bath has
`H_B = (Δ/2) Σ X_{b_i}`.
"""
struct SiteCoupling <: BathCoupling
    terms::Vector{Tuple{Float64,String,String}}
    sites::Vector{Int}
end
SiteCoupling(A::String; sites) = SiteCoupling([(1.0, A, "Z")], collect(sites))
bath_field(::SiteCoupling) = "X"

"""
Exchange of excitations with the bath: a flip of `s_i` into its ground state in the transverse field `h` with weight 1,
and the reverse. The coupling `Σ σ⁺σ⁻ + h.c.` of arXiv:2404.12175.
"""
exchange(h::Real; sites) = SiteCoupling([(0.5, "Z", "Z"), (0.5 * sign(h), "Y", "Y")], collect(sites))

coupling_terms((; terms, sites)::SiteCoupling) =
    [OperatorTerm(w, system_site(i) => A, bath_site(i) => B) for i in sites for (w, A, B) in terms]

"""Ground state `|Ω⟩` and excited state of a bath spin."""
bath_states(c::BathCoupling) = bath_field(c) == "X" ? ([1, -1] / √2, [1, 1] / √2) : ([0.0, 1.0], [1.0, 0.0])

# Chain layout [s_1, b_1, s_2, b_2, …].
system_site(i) = 2i - 1
bath_site(i) = 2i

"""Terms of `H_SB = H_S + H_B + V_SB` on the `2N` sites of the chain."""
function H_SB(m::Model, V_SB::Coupling, g::Real, Δ::Real)
    terms = relabel.(H_S(m), system_site)
    for i in 1:m.N
        push!(terms, OperatorTerm(Δ / 2, bath_site(i) => V_SB.field))
        push!(terms, OperatorTerm(g, system_site(i) => V_SB.system, bath_site(i) => V_SB.bath))
    end
    return terms
end

# ---------------------------------------------------------------------------- assembly

"""Action on a basis bit (0 is spin up): the new bit and the amplitude."""
act(::Val{:X}, bit) = (1 - bit, 1.0)
act(::Val{:Y}, bit) = (1 - bit, bit == 0 ? 1.0im : -1.0im)
act(::Val{:Z}, bit) = (bit, bit == 0 ? 1.0 : -1.0)
act(::Val{:ProjDn}, bit) = (bit, float(bit))

"""
    assemble(terms, n)      -> SparseMatrixCSC on n spins (spin i is bit i-1), real if possible
    assemble(terms, sites)  -> MPO
"""
function assemble(terms::Vector{OperatorTerm}, n::Integer)
    rows, columns, values = Int[], Int[], ComplexF64[]
    for term in terms, state in 0:2^n-1
        image, amplitude = state, complex(term.coefficient)
        for (site, name) in Iterators.reverse(term.factors)
            bit, factor = act(Val(Symbol(name)), (image >> (site - 1)) & 1)
            image = (image & ~(1 << (site - 1))) | (bit << (site - 1))
            amplitude *= factor
        end
        iszero(amplitude) && continue
        push!(rows, image + 1), push!(columns, state + 1), push!(values, amplitude)
    end
    H = sparse(rows, columns, values, 2^n, 2^n)
    return all(isreal, nonzeros(H)) ? real(H) : H
end

function assemble(terms::Vector{OperatorTerm}, sites::Vector{<:Index})
    sum_of_terms = OpSum()
    for term in terms
        sum_of_terms += (term.coefficient, Iterators.flatten((name, site) for (site, name) in term.factors)...)
    end
    return MPO(sum_of_terms, sites)
end

"""Ground-state energy, by ED up to 12 spins and DMRG beyond."""
function ground_state_energy(m::Model)
    terms = H_S(m)
    m.N <= 12 && return eigsolve(assemble(terms, m.N), normalize!(randn(Xoshiro(1), 2^m.N)), 1, :SR; ishermitian=true)[1][1]
    sites = siteinds("S=1/2", m.N)
    return dmrg(assemble(terms, sites), random_mps(Xoshiro(1), sites; linkdims=10); nsweeps=12,
                maxdim=[10, 20, 50, 100, 200], cutoff=1e-11, outputlevel=0)[1]
end

relative_energy(E, E_GS) = abs((E - E_GS) / E_GS)
