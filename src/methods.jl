# A method splits the Hamiltonian into groups of commuting blocks and a cycle into layers.
# Each layer evolves one group for some time. ED sums the blocks of a group into a matrix,
# tensor networks turn them into gates, so both run the same circuit.

struct Block
    sites::UnitRange{Int}
    terms::Vector{OperatorTerm}
end

"""
Evolve `group` for `time`. The layer exposes every spin to `pulses` noisy pulses and takes `rounds` rounds of parallel
two-spin gates.
"""
struct Layer
    group::Int
    time::Float64
    pulses::Int
    rounds::Int
end

abstract type Method end

"""The full Hamiltonian at once: TDVP in steps of at most `tau` for tensor networks, exact for ED."""
Base.@kwdef struct TDVP <: Method
    tau::Float64 = 0.1
end
"""Second-order Trotter in steps of at most `tau`, split into cells `(s_i, b_i)` and bonds."""
Base.@kwdef struct Trotter <: Method
    tau::Float64 = 0.1
end
"""`slices` second-order steps per cycle of global rotations and native phase gates."""
Base.@kwdef struct NativeCircuit <: Method
    slices::Int = 2
end

"""
The circuit of `NativeCircuit` in steps of fixed length `T`, so that the gate phases are the same in all cycles. The
cycle times are whole multiples of `T`.
"""
struct FixedPhases <: Method
    T::Float64
end

groups(::TDVP, terms, N) = [[Block(1:2N, terms)]]
function groups(::Trotter, terms, N)
    cells = [system_site(i):bath_site(i) for i in 1:N]
    bonds = [system_site(i):system_site(i + 1) for i in 1:N-1]
    return split_terms(terms, [cells, bonds])
end
function groups(::Union{NativeCircuit,FixedPhases}, terms, N)
    windows = [system_site(i):min(system_site(i + 1), 2N) for i in 1:N]
    return split_terms(terms, [[j:j for j in 1:2N], windows])
end

"""Give each term to the first block that contains it."""
function split_terms(terms, block_groups)
    blocks = [[Block(sites, OperatorTerm[]) for sites in group] for group in block_groups]
    every_block = reduce(vcat, blocks)
    for term in terms
        k = findfirst(block -> sites_of(term) ⊆ block.sites, every_block)
        k === nothing && throw(ArgumentError("a term on sites $(sites_of(term)) fits no gate; use TDVP"))
        push!(every_block[k].terms, term)
    end
    return [filter(block -> !isempty(block.terms), group) for group in blocks]
end

steps(t, tau) = max(1, ceil(Int, t / tau - 1e-12))

layers(::TDVP, t) = [Layer(1, t, 1, 0)]
layers(method::Trotter, t) = strang(t, steps(t, method.tau), (1, 1), (1, 2))
# The interaction graph has degree 3, so a phase layer takes three rounds of parallel gates.
layers(method::NativeCircuit, t) = strang(t, method.slices, (1, 0), (3, 3))
function layers((; T)::FixedPhases, t)
    n = round(Int, t / T)
    n >= 1 && n * T ≈ t || throw(ArgumentError("the cycle time $t is no multiple of T = $T"))
    return strang(t, n, (1, 0), (3, 3))
end

"""`A(dt/2) B(dt) A(dt) … B(dt) A(dt/2)`, with the pulses and rounds of the layers `A` and `B`."""
function strang(t, n, A, B)
    dt = t / n
    inner = [[Layer(2, dt, B...), Layer(1, k == n ? dt / 2 : dt, A...)] for k in 1:n]
    return [Layer(1, dt / 2, A...); reduce(vcat, inner)]
end
