# Cooling cycles with a coupling g f(s) V that changes during the cycle, -t/2 ≤ s ≤ t/2. The protocols of Lloyd et al.
# (arXiv:2404.12175, 2506.21318) and of Lin Lin et al. (arXiv:2308.15676, 2503.15827, 2508.05703) differ only in the
# filter f, the coupling and what is random. For weak coupling a cycle applies the jump operator
#
#   K = ∫ ds f(s) exp(iΔs) A(s),   ⟨i|K|j⟩ = f̂(λ_i - λ_j + Δ) ⟨i|A|j⟩,   f̂(ω) = ∫ ds f(s) exp(iωs),
#
# with rate g². It lowers the energy by about Δ.

# ---------------------------------------------------------------------------- protocol

"""
    ModulatedProtocol(V; g, f, t, Δ=0, random_times=false, t_R=0, random_t_R=false, sequential=false, rewind=false)

Cycles of length `t` with the coupling `g f(s) V`. Each cycle draws a bath frequency from `Δ` and a coupling from the list
`V`, or takes the couplings in turn if `sequential`. With `random_times`, for constant `f` only, it lasts a time drawn uniformly
from `[0, 2t]`. After it the system evolves alone for the time `t_R`, or for an
exponentially distributed time with this mean if `random_t_R`. With `rewind` the cycle runs forward and backward in time
with half the coupling. It then applies `exp(g² ℒ_K)` without evolution by `H_S`, where `K` is taken in the interaction
picture that starts at `s = -t/2`.
"""
struct ModulatedProtocol{F<:Filter}
    V::Vector{SiteCoupling}
    g::Float64
    f::F
    t::Float64
    Δ::Vector{Float64}
    random_times::Bool
    t_R::Float64
    random_t_R::Bool
    sequential::Bool
    rewind::Bool
end
function ModulatedProtocol(V; g, f, t, Δ=0.0, random_times=false, t_R=0.0, random_t_R=false, sequential=false, rewind=false)
    random_times && f != Constant() && throw(ArgumentError("cycles of random length need a constant coupling"))
    return ModulatedProtocol([V;], Float64(g), f, Float64(t), Float64[Δ;], random_times, Float64(t_R), random_t_R, sequential, rewind)
end

"""One cycle: the index of the coupling, the bath frequency, the length and the time alone."""
struct ModulatedCycle
    V::Int
    Δ::Float64
    t::Float64
    t_R::Float64
end
draw_cycles(rng::AbstractRNG, p::ModulatedProtocol, n::Integer) =
    [ModulatedCycle(p.sequential ? mod1(k, length(p.V)) : rand(rng, 1:length(p.V)), rand(rng, p.Δ),
                    p.random_times ? 2p.t * rand(rng) : p.t, p.random_t_R ? p.t_R * randexp(rng) : p.t_R) for k in 1:n]

"""All bath spins that take part."""
bath((; V)::ModulatedProtocol) = SiteCoupling(V[1].terms, sort(union((c.sites for c in V)...)))

# ---------------------------------------------------------------------------- circuit

"""First-order steps of length `T` of a kicked chain, `exp(-iT Σ bonds) exp(-iT Σ fields)`, with the coupling after each."""
struct Kicked <: Method
    T::Float64
end

"""
Cycles and weights whose mean is the mean over `Δ`, the couplings and the cycle time, with `nodes` Gauss-Legendre points for a
random time. Every element is one cycle in turn if the protocol is `sequential`. All rest for the time `t_R`.
"""
function mean_cycles(p::ModulatedProtocol; nodes::Int, t_R=p.t_R)
    weighted(V) = [(ModulatedCycle(v, Δ, t, t_R), w) for v in V for Δ in p.Δ for (t, w) in zip(time_nodes(p, nodes)...)]
    return p.sequential ? weighted.(eachindex(p.V)) : [weighted(eachindex(p.V))]
end

# System layers of one step before and after the coupling acts. All but Kicked are symmetric around it.
before(::TDVP, dt) = [Layer(1, dt / 2, 1, 0)]
after(::TDVP, dt) = [Layer(1, dt / 2, 1, 0)]
before(::Trotter, dt) = [Layer(2, dt / 2, 2, 2), Layer(1, dt / 2, 1, 0)]
after(::Trotter, dt) = [Layer(1, dt / 2, 1, 0), Layer(2, dt / 2, 2, 2)]
before(::Kicked, dt) = [Layer(1, dt, 1, 0), Layer(2, dt, 2, 2)]
after(::Kicked, dt) = Layer[]
system_groups(::TDVP) = 1
system_groups(::Method) = 2
number_of_steps((; T)::Kicked, t) = round(Int, t / T)
number_of_steps(method::Method, t) = steps(t, method.tau)
# Length of each of the `n` steps of the time alone `t_R`.
rest_step((; T)::Kicked, t_R, n) = T
rest_step(::Method, t_R, n) = t_R / max(n, 1)

# With TDVP(tau) an exact state evolves exactly between couplings at distance tau.
split_system(::TDVP, terms, N) = [[Block(1:2N, terms)]]
split_system(::Method, terms, N) = groups(NativeCircuit(), terms, N)

"""Groups of `H_S`, then `H_B/Δ`, then one group per coupling."""
function modulated_groups(method::Method, m::Model, p::ModulatedProtocol)
    cell(i) = system_site(i):bath_site(i)
    field = [Block(bath_site(i):bath_site(i), [OperatorTerm(0.5, bath_site(i) => "X")]) for i in bath(p).sites]
    couplings = [[Block(cell(i), coupling_terms(SiteCoupling(c.terms, [i]))) for i in c.sites] for c in p.V]
    return [split_system(method, relabel.(H_S(m), system_site), m.N); [field]; couplings]
end

"""Times `s_l` of the couplings and the step between them."""
function grid(method::Method, t)
    n = number_of_steps(method, t)
    return [(l - (n + 1) / 2) * t / n for l in 1:n], t / n
end

"""
Mean of `exp(-iω t_R)` over the time alone, for a frequency `ω` of the system. A kicked chain rests for whole periods, and
`ω` is a quasi-energy.
"""
rest_average(::Method, p::ModulatedProtocol, ω) = p.random_t_R ? 1 / (1 + im * ω * p.t_R) : cis(-ω * p.t_R)
function rest_average(method::Kicked, p::ModulatedProtocol, ω)
    (; T) = method
    p.random_t_R || return cis(-ω * T * number_of_steps(method, p.t_R))
    iszero(p.t_R) && return complex(1.0)
    a, z = T / p.t_R, cis(-ω * T)            # P(n) = exp(-(n-1/2)a) - exp(-(n+1/2)a) for n ≥ 1, from rounding t_R / T
    return 1 - exp(-a / 2) + z * exp(-a / 2) * (1 - exp(-a)) / (1 - z * exp(-a))
end

"""Layers of a cycle, one vector per time step, and the duration of each step."""
function step_layers(method::Method, p::ModulatedProtocol, cycle::ModulatedCycle)
    s, ds = grid(method, cycle.t)
    bath_group, kick = system_groups(method) + 1, system_groups(method) + 1 + cycle.V
    f = weights(p.f, s, ds)
    n_V = length(p.V[cycle.V].terms)              # every term of the coupling takes a round of gates
    phases = cycle.Δ .* s .+ (eltype(f) <: Real ? zero(s) : angle.(f))
    couplings = p.g .* (eltype(f) <: Real ? f : abs.(f))
    circuit = map(eachindex(s)) do l
        advance = phases[l] - (l == 1 ? 0.0 : phases[l-1])
        [before(method, ds); Layer(bath_group, advance, 0, 0); Layer(kick, couplings[l] / (p.rewind ? 2 : 1), n_V, n_V); after(method, ds)]
    end
    p.rewind && append!(circuit, [backward.(reverse(step), kick) for step in reverse(circuit)])
    n_R = iszero(cycle.t_R) ? 0 : number_of_steps(method, cycle.t_R)
    dt = rest_step(method, cycle.t_R, n_R)
    append!(circuit, [[before(method, dt); after(method, dt)] for _ in 1:n_R])
    return merge_layers.(circuit), [fill(ds, length(circuit) - n_R); fill(dt, n_R)]
end
backward(layer::Layer, kick) = layer.group == kick ? layer : Layer(layer.group, -layer.time, layer.pulses, layer.rounds)

"""Join neighbouring layers of the same group."""
function merge_layers(circuit)
    merged = Layer[]
    for layer in circuit
        if !isempty(merged) && last(merged).group == layer.group
            merged[end] = Layer(layer.group, last(merged).time + layer.time, max(last(merged).pulses, layer.pulses), max(last(merged).rounds, layer.rounds))
        else
            push!(merged, layer)
        end
    end
    return merged
end

schedule(::Noiseless, method::Method, p::ModulatedProtocol, cycle) = merge_layers(reduce(vcat, first(step_layers(method, p, cycle))))
function schedule((; κ)::Depolarizing, method::Method, p::ModulatedProtocol, cycle)
    circuit, durations = step_layers(method, p, cycle)
    return [x for (step, dt) in zip(circuit, durations) for x in [step; Channel(exp(-2κ * dt))]]
end
schedule(noise::Union{PulseErrors,GateErrors,KrausErrors}, method::Method, p::ModulatedProtocol, cycle) =
    with_errors(noise, method, schedule(Noiseless(), method, p, cycle))
