"""
    Protocol(V_SB; g, t, Δ, random_times=true)

Each cycle `m` draws its bath frequency at random from the `R` values `Δ[r] = Δ_r` and, if
`random_times`, its cycle time `t_m` uniformly from `[0, 2t]`; otherwise `t_m = t`. The coupling
`V_SB` is named as in [`Coupling`](@ref).
"""
struct Protocol
    V_SB::Coupling
    g::Float64
    t::Float64
    Δ::Vector{Float64}
    random_times::Bool
end
Protocol(V_SB::Symbol; g, t, Δ, random_times=true) = Protocol(Coupling(V_SB), g, t, Δ, random_times)

bath((; V_SB)::Protocol) = V_SB

"""`(Δ_r, t_m)` of `n` cycles. Methods given the same cycles can be compared one by one."""
draw_cycles(rng::AbstractRNG, p::Protocol, n::Integer) =
    [(rand(rng, p.Δ), p.random_times ? 2p.t * rand(rng) : p.t) for _ in 1:n]

"""Cycle times and weights of the average: Gauss-Legendre on `[0, 2t]`, or `t` alone."""
function time_nodes(p, nodes::Int)
    p.random_times || return [p.t], [1.0]
    F = eigen(SymTridiagonal(zeros(nodes), [k / √(4k^2 - 1) for k in 1:nodes-1]))
    return p.t .* (1 .+ F.values), F.vectors[1, :] .^ 2
end

"""Cycles and weights whose mean is the mean over `Δ_r` and `t_m`, with `nodes` points for a random `t_m`."""
mean_cycles(p::Protocol; nodes::Int) = [[((Δ_r, t_m), w) for Δ_r in p.Δ for (t_m, w) in zip(time_nodes(p, nodes)...)]]

"""Resonant bath frequencies `Δ_r = ϵ_{k_r}` on `R` evenly spaced modes of the Ising chain."""
function resonant_frequencies(m::Ising, R::Integer)
    1 <= R <= m.N || throw(ArgumentError("R must lie in 1:N, got R=$R for N=$(m.N)"))
    return mode_energies(m)[[round(Int, r * (m.N + 1) / (R + 1)) for r in 1:R]]
end

"""Smallest and largest mode energy `ϵ_m`, `ϵ_M` of the infinite Ising chain."""
function band(m::Ising)
    iszero(m.hz) || throw(ArgumentError("the band is known only for hz = 0"))
    return 2abs(abs(m.h) - abs(m.J)), 2(abs(m.h) + abs(m.J))
end

"""`R` equidistant bath frequencies from `ϵ_m - margin` to `ϵ_M + margin`."""
function equidistant_frequencies(m::Ising, R::Integer; margin::Real=0)
    ϵ_m, ϵ_M = band(m)
    return equidistant_frequencies(ϵ_m - margin, ϵ_M + margin, R)
end
equidistant_frequencies(Δ_1::Real, Δ_R::Real, R::Integer) =
    R == 1 ? [(Δ_1 + Δ_R) / 2] : collect(range(Δ_1, Δ_R; length=R))

"""Number `R` of bath frequencies with one per linewidth `√(3/2)/t` over a window of width `W` (arXiv:2606.20551)."""
frequencies_per_linewidth(W::Real, t::Real) = floor(Int, √(2 / 3) * W * t) + 1
