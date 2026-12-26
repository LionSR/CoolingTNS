"""
    Ramp(θ_0, T, cooling=nothing)

Adiabatic preparation of the ground state of `Ising(N, θ)`: `θ(s)` changes linearly from `θ_0` in the time `T`. The start is
the ground state at `θ_0`, or, to treat noise in the same way as for cooling, what the protocol `cooling` reaches at `θ_0`.
"""
struct Ramp
    θ_0::Float64
    T::Float64
    cooling::Union{Nothing,Protocol}
end
Ramp(θ_0, T) = Ramp(θ_0, T, nothing)

"""The chains `Ising(N, θ(s))` of the ramp to `m`, for `s` in `[0, 1]`."""
path(m::Ising, (; θ_0)::Ramp) = s -> Ising(m.N, θ_0 + s * (atan(m.h, m.J) - θ_0); m.hz, m.bc)

"""
    ramp!(state, model, ramp, method; noise=Noiseless())

Evolve `state` along the ramp, with the Hamiltonian at the midpoint of every step `method.tau`. The bath spins are idle.
"""
function ramp!(state, m::Ising, ramp::Ramp, method::Method; noise::Noise=Noiseless())
    chain = path(m, ramp)
    n = steps(ramp.T, method.tau)
    idle = Coupling(:ZZ)
    prepare_bath!(state, idle)
    attach_bath!(state, idle)
    for k in 1:n
        terms = relabel.(H_S(chain((k - 1 / 2) / n)), system_site)
        generators = prepare(state, method, groups(method, terms, m.N), m.N)
        apply_schedule!(state, method, generators, schedule(noise, method, ramp.T / n))
    end
    return reset_bath!(state, idle)
end
