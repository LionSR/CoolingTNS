# Noise on every system and bath spin, as one-spin channels between the layers of a cycle.

abstract type Noise end

struct Noiseless <: Noise end

"""
Depolarizing noise that acts on the spins all the time with strength `κ`: in a time `t` it shrinks the Bloch vector
of every spin by `exp(-2κt)`. A free spin then has populations `(1 ± exp(-2κt))/2`, like a mode of
arXiv:2503.24330 at the same `κ`. The fermionic noise there is Gaussian and commutes with `H_SB`. Spin
depolarization does neither, so it is split into channels between the layers.
"""
struct Depolarizing <: Noise
    κ::Float64
end

"""Gate errors: every pulse on a spin is followed by a random Pauli operator with probability `p`."""
struct PulseErrors <: Noise
    p::Float64
end

"""
Gate errors: a random Pauli operator on each spin with probability `p_1` after every layer of one-spin rotations and `p_2` after
every round of parallel two-spin gates. For two-spin depolarizing errors `p_2` is the infidelity `1 - F_2` of a gate, but the errors of the two
spins are taken as independent. Idle spins have the same errors. A cell of [`Trotter`](@ref) counts as one two-spin gate.
"""
struct GateErrors <: Noise
    p_1::Float64
    p_2::Float64
end

"""
    KrausErrors(; pulse=identity_channel, round=identity_channel, reset=0.0)

Errors of any kind on small exact systems: the Kraus operators `pulse` act on every spin after every layer of one-spin rotations and `round`
after every round of parallel two-spin gates. A bath spin starts the cycle excited with probability `reset`.
"""
Base.@kwdef struct KrausErrors <: Noise
    pulse::Vector{Matrix{ComplexF64}} = identity_channel
    round::Vector{Matrix{ComplexF64}} = identity_channel
    reset::Float64 = 0.0
end
const identity_channel = [Matrix{ComplexF64}(I, 2, 2)]
const PAULIS = (PAULI_X, PAULI_Y, PAULI_Z) = ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1]
depolarizing(p) = [√(1 - p) * identity_channel[1], (√(p / 3) * σ for σ in PAULIS)...]
phase_damping(p) = [√(1 - p) * identity_channel[1], √p * PAULI_Z]
"""Decay to `|0⟩`, the state `Z = 1`."""
amplitude_damping(p) = [ComplexF64[1 0; 0 √(1 - p)], ComplexF64[0 √p; 0 0]]

"""Kraus operators that act on every spin."""
struct KrausChannel
    operators::Vector{Matrix{ComplexF64}}
end

"""Depolarizing channel on every spin that shrinks the Bloch vector by `f`."""
struct Channel
    f::Float64
end

"""The layers and noise channels of one cycle of time `t`, in the order they act."""
schedule(::Noiseless, method::Method, t) = layers(method, t)
schedule(noise::Union{PulseErrors,GateErrors,KrausErrors}, method::Method, t) = with_errors(noise, method, layers(method, t))

"""The layers, each followed by the channels of its errors."""
with_errors(noise, ::Method, layers) = [x for layer in layers for x in (layer, errors(noise, layer)...)]
with_errors(::Union{GateErrors,KrausErrors}, ::TDVP, layers) = throw(ArgumentError("gate errors need a circuit, not TDVP"))
errors((; pulse, round)::KrausErrors, (; pulses, rounds)::Layer) =
    iszero(rounds) ? fill(KrausChannel(pulse), pulses) : fill(KrausChannel(round), rounds)
errors(noise, layer) = (f = bloch_factor(noise, layer); isone(f) ? () : (Channel(f),))
bloch_factor((; p)::PulseErrors, layer::Layer) = (1 - 4p / 3)^layer.pulses
bloch_factor((; p_1, p_2)::GateErrors, (; pulses, rounds)::Layer) = iszero(rounds) ? (1 - 4p_1 / 3)^pulses : (1 - 4p_2 / 3)^rounds

# Equal channels in the gaps of A(dt/2) B(dt) A(dt/2) keep the splitting symmetric, so its error is dt².
function schedule((; κ)::Depolarizing, method::Method, t)
    circuit = layers(method, t)
    channel = Channel(exp(-2κ * t / (length(circuit) - 1)))
    return [first(circuit); [step for layer in circuit[2:end] for step in (channel, layer)]]
end
function schedule((; κ)::Depolarizing, method::TDVP, t)
    n = steps(t, method.tau)
    half, full = Channel(exp(-κ * t / n)), Channel(exp(-2κ * t / n))
    return [half; [step for k in 1:n for step in (Layer(1, t / n, 1, 0), k == n ? half : full)]]
end

"""Apply the steps of a [`schedule`](@ref) to a state."""
function apply_schedule!(state, method, generators, schedule)
    foreach(step -> apply!(state, method, generators, step), schedule)
    return state
end
apply!(state, method::Method, generators, layer::Layer) = evolve!(state, method, generators, layer)
apply!(state, method::Method, generators, channel::Channel) = depolarize!(state, channel.f)
apply!(state, method::Method, generators, channel::KrausChannel) = apply_channel!(state, channel)

"""Errors of the bath reset, on a bath that was just attached."""
excite_bath!(state, ::BathCoupling, ::Noise) = state
