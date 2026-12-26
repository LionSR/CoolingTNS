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
        attach_bath!(state, V_SB)
        excite_bath!(state, V_SB, noise)
        apply_schedule!(state, method, circuit(cycle)...)
        reset_bath!(state, V_SB)
        n % every == 0 || continue
        push!(E, expectation(state, H))
        push!(observed, observe(state))
    end
    return (; E, observed)
end
