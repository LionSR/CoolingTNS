"""`E = Tr(H_S ρ_S)`."""
energy(state, m::Model) = expectation(state, system_operator(state, m))

"""The function that gives the generators and the schedule of a cycle."""
function circuits(state, m::Model, (; V_SB, g)::Protocol, method::Method, noise::Noise)
    prepared = Dict{Float64,Any}()        # one entry per bath frequency
    return function ((Δ_r, t_m),)
        generators = get!(prepared, Δ_r) do
            prepare(state, method, groups(method, H_SB(m, V_SB, g, Δ_r), m.N), m.N)
        end
        return generators, schedule(noise, method, t_m)
    end
end
function circuits(state, m::Model, p::ModulatedProtocol, method::Method, noise::Noise)
    generators = prepare(state, method, modulated_groups(method, m, p), m.N, bath(p).sites)
    return cycle -> (generators, schedule(noise, method, p, cycle))
end

function interact!(state, V_SB, method, circuit, cycle, noise)
    attach_bath!(state, V_SB)
    excite_bath!(state, V_SB, noise)
    apply_schedule!(state, method, circuit(cycle)...)
end

"""
    cool!(state, model, protocol, method, cycles; noise=Noiseless(), observe=state -> nothing, every=1)

Apply the cooling cycles from [`draw_cycles`](@ref) to `state`, in place: attach the bath
in its ground state `|Ω⟩`, evolve with `H_SB` for the time `t_m`, reset the bath. Returns `E` before the
first cycle and after each `every`-th one, and the values of `observe(state)` at the same times. `noise`
is [`Depolarizing`](@ref)`(κ)`, [`PulseErrors`](@ref)`(p)`, [`GateErrors`](@ref)`(p_1, p_2)` or, for exact states, [`KrausErrors`](@ref).
"""
function cool!(state, m::Model, protocol::Union{Protocol,ModulatedProtocol}, method::Method, cycles; noise::Noise=Noiseless(), observe=state -> nothing, every::Int=1)
    V_SB = bath(protocol)
    H = system_operator(state, m)
    circuit = circuits(state, m, protocol, method, noise)
    prepare_bath!(state, V_SB)
    E, observed = [expectation(state, H)], [observe(state)]
    for (n, cycle) in enumerate(cycles)
        interact!(state, V_SB, method, circuit, cycle, noise)
        reset_bath!(state, V_SB)
        n % every == 0 || continue
        push!(E, expectation(state, H))
        push!(observed, observe(state))
    end
    return (; E, observed)
end

detune(::Protocol, cycle, Δ) = (Δ, last(cycle))
detune(::ModulatedProtocol, cycle, Δ) = ModulatedCycle(cycle.V, Δ, cycle.t, cycle.t_R)
active_sites(::Protocol, cycle, N) = 1:N
active_sites(p::ModulatedProtocol, cycle, N) = sort(p.V[cycle.V].sites)

"""
    feedback!(state::Trajectory, model, protocol, method, cycles, policy;
              noise=Noiseless(), readout=0, readout_rng=Xoshiro(), policy_rng=Xoshiro())

Run the circuits of `cool!`, replacing only the detuning. Before each cycle,
`policy(history, policy_rng)` selects a value in `protocol.Δ`. History is initially
empty. Its entries are completed cycles' `(Δ, sites, bits)` with active sites in
ascending order and true for a reported excitation in the bath field basis.
Independent bit errors with probability `readout` affect reports only.

Use separate seeded generators for the trajectory, readout and policy. Supply the
same pre-drawn cycles to match times and couplings across policies. Returns total
energies (including the initial value) and the report history. Neither energies
nor simulator randomness are passed to the policy.
"""
function feedback!(state::Trajectory, m::Model, p::Union{Protocol,ModulatedProtocol},
                   method::Method, cycles, policy; noise::Noise=Noiseless(),
                   readout=0.0, readout_rng=Xoshiro(), policy_rng=Xoshiro())
    0 <= readout <= 1 || throw(ArgumentError("invalid bit error probability"))
    (state.rng === readout_rng || state.rng === policy_rng || policy_rng === readout_rng) &&
        throw(ArgumentError("use distinct trajectory, readout and policy streams"))
    c = bath(p)
    H = system_operator(state, m)
    circuit = circuits(state, m, p, method, noise)
    prepare_bath!(state, c)
    E = [expectation(state, H)]
    history = NamedTuple[]
    measured = falses(m.N)
    for template in cycles
        Δ = Float64(policy(copy(history), policy_rng))
        isfinite(Δ) && Δ in p.Δ || throw(ArgumentError("detuning outside protocol grid"))
        cycle = detune(p, template, Δ)
        interact!(state, c, method, circuit, cycle, noise)
        reset_bath!(state, c, measured)
        sites = Tuple(active_sites(p, cycle, m.N))
        bits = map(i -> measured[i] ⊻ (rand(readout_rng) < readout), sites)
        push!(history, (; Δ, sites, bits))
        push!(E, expectation(state, H))
    end
    return (; E, history)
end
