# Cooling against unitary preparation at equal gate errors: circuits of rotations exp(-iβ h Σ X) and bond gates exp(-iγ J Σ Z Z).
# They start from the product state that is the ground state of the field. A linear ramp θ(s) and a variational circuit differ only in the angles.
# Errors as in compare_large.jl: p_2 on every spin after each of the two rounds of bond gates, p_1 = p_2 / 10 after each layer of rotations.
#
#   julia -p 32 --project=. scripts/preparation.jl circuits Results/preparation     # lowest e of a ramp and of variational circuits
#   julia -p 32 --project=. scripts/preparation.jl hold Results/preparation         # after the ramp: free evolution or cooling
using Distributed
@everywhere begin
using CoolingTNS, LinearAlgebra, Random, Statistics
using CoolingTNS: Layer, Trotter, groups, prepare, with_errors, apply_schedule!, prepare_bath!, reset_bath!, relabel, system_site, H_S,
                  system_operator, expectation, draw_cycles, step_filtered, exchange, NetworkState
BLAS.set_num_threads(1)
const METHOD = Trotter(tau=1.0)
const FIELD, BONDS = 1, 2
cold(m) = [1, -sign(m.h)] / √2
rotation(β) = Layer(FIELD, β, 1, 0)
bond_gates(γ) = Layer(BONDS, γ, 1, 2)
rounds(circuit) = sum(l -> l.rounds, circuit)

"""Angles `(γ_1, β_1, γ_2, β_2, …)` in units of time, as layers."""
variational(angles) = [isodd(k) ? bond_gates(x) : rotation(x) for (k, x) in enumerate(angles)]
"""`n` second-order steps of length `tau` along `θ(s)` from `π/2` to `θ`."""
function ramp_angles(θ, n, tau)
    θs = [π / 2 + (k - 0.5) / n * (θ - π / 2) for k in 1:n]
    angles = reduce(vcat, [[tau * cos(x) / cos(θ), tau * sin(x) / sin(θ)] for x in θs])
    angles[end] /= 2            # symmetric splitting: the first half rotation leaves the start unchanged
    return angles
end
"""Evolution under `H_S` for the time `t`."""
free(t) = (n = round(Int, t); [rotation(0.5); reduce(vcat, [[bond_gates(1.0), rotation(k == n ? 0.5 : 1.0)] for k in 1:n])])

system_groups(m) = groups(METHOD, relabel.(H_S(m), system_site), m.N)
generators(state::ExactDensity, m) = prepare(state, METHOD, system_groups(m), m.N, Int[])
generators(state::NetworkState, m) = prepare(state, METHOD, system_groups(m), m.N)
"""Apply a circuit to the system. On a tensor network the bath spins are idle and are reset at the end."""
run_circuit!(state::ExactDensity, m, G, noise, circuit) = apply_schedule!(state, METHOD, G, with_errors(noise, METHOD, circuit))
function run_circuit!(state::NetworkState, m, G, noise, circuit)
    apply_schedule!(state, METHOD, G, with_errors(noise, METHOD, circuit))
    return reset_bath!(state, exchange(m.h; sites=1:m.N))
end
relative(m) = (E_GS = ground_state_energy(m); state -> relative_energy(energy(state, m), E_GS))

"""Minimum of `f` by the method of Nelder and Mead."""
function minimum_of(f, x; step=0.2, evaluations=100length(x))
    points = [copy(x) for _ in 0:length(x)]
    foreach(i -> points[i+1][i] += step, eachindex(x))
    values = f.(points)
    count = length(points)
    while count < evaluations && maximum(values) - minimum(values) > 1e-7
        order = sortperm(values); points, values = points[order], values[order]
        centre = mean(points[1:end-1])
        try_at(c) = (y = centre .+ c .* (points[end] .- centre); (y, f(y)))
        y, v = try_at(-1.0); count += 1
        if v < values[1]
            z, w = try_at(-2.0); count += 1
            (points[end], values[end]) = w < v ? (z, w) : (y, v)
        elseif v < values[end-1]
            points[end], values[end] = y, v
        else
            z, w = try_at(0.5); count += 1
            if w < values[end]
                points[end], values[end] = z, w
            else
                for i in 2:length(points); points[i] = (points[1] .+ points[i]) ./ 2; values[i] = f(points[i]); end
                count += length(x)
            end
        end
    end
    k = argmin(values)
    return points[k], values[k]
end

"""`e` of a circuit for the averaged noise: exact for `N ≤ 8`, as an MPO with bond dimension `D` otherwise."""
function evaluator(N, θ, noise; D=64)
    m = Ising(N, θ); e = relative(m)
    fresh() = N <= 8 ? ExactDensity(m; initial=cold(m)) : DensityOperator(m; initial=cold(m), truncation=Truncation(cutoff=1e-14, maxdim=D))
    first_state = fresh()
    N <= 8 || prepare_bath!(first_state, exchange(m.h; sites=1:N))
    G = generators(first_state, m)
    return function (angles)
        state = deepcopy(first_state)
        return e(run_circuit!(state, m, G, noise, variational(angles)))
    end
end

function best_circuit((θ, p_2, d))
    noise = GateErrors(p_2 / 10, p_2)
    f, large = evaluator(8, θ, noise), evaluator(40, θ, noise)
    ramps = [ramp_angles(θ, d, tau) for tau in (0.4, 0.6, 0.8, 1.0, 1.2, 1.5)]
    ramp = argmin(f, ramps)
    angles, e_8 = minimum_of(f, ramp)
    return (θ / π, p_2, d, rounds(variational(angles)), f(ramp), large(ramp), e_8, large(angles), evaluator(40, θ, noise; D=32)(angles), join(round.(angles; digits=4), " "))
end

"""Cooled or free evolution of one trajectory after the ramp: rows `(rounds, E)`."""
function trajectory(θ, p_2, kind, D, seed; N=40, total=420, t=3.0)
    m = Ising(N, θ); noise = GateErrors(p_2 / 10, p_2); V = exchange(m.h; sites=1:N)
    state = Trajectory(m; initial=cold(m), truncation=Truncation(cutoff=1e-9, maxdim=D), rng=Xoshiro(seed))
    prepare_bath!(state, V)
    G = generators(state, m)
    start = kind == "cool only" ? Layer[] : variational(ramp_angles(θ, 3, 1.0))
    isempty(start) || run_circuit!(state, m, G, noise, start)
    r_0 = isempty(start) ? 0 : rounds(start)
    if kind == "ramp, free"
        H = system_operator(state, m)
        E = [expectation(state, H)]
        for _ in 1:total÷rounds(free(t)); run_circuit!(state, m, G, noise, free(t)); push!(E, expectation(state, H)); end
        return r_0 .+ rounds(free(t)) .* (0:length(E)-1), E
    end
    protocol = step_filtered(m, V; angle=1.0, t)
    r = 14                                                            # rounds in a cycle of three steps
    result = cool!(state, m, protocol, METHOD, draw_cycles(Xoshiro(seed), protocol, total ÷ r); noise)
    return r_0 .+ r .* (0:length(result.E)-1), result.E
end
end

write_rows(path, head, rows) = (mkpath(dirname(path)); open(io -> (println(io, head); foreach(r -> println(io, join(r, ",")), rows)), path, "w"))
circuits(out) = write_rows(joinpath(out, "circuits.csv"), "theta,p_2,d,rounds,ramp_8,ramp_40,variational_8,variational_40,variational_40_D32,angles",
    pmap(best_circuit, [(θ, p_2, d) for d in 4:-1:1 for θ in (π / 6, 0.28π, π / 3) for p_2 in (3e-4, 1e-3, 3e-3)]))
function hold(out; M=128)
    settings = [(θ, p_2, kind, D) for θ in (0.28π, π / 3) for p_2 in (3e-4, 1e-3) for (kind, D) in (("ramp, free", 16), ("ramp, free", 32), ("ramp, cool", 16), ("cool only", 16))]
    results = pmap(x -> trajectory(x[1]..., x[2]), [(s, seed) for s in settings for seed in 1:M])
    rows = []
    for (i, (θ, p_2, kind, D)) in enumerate(settings)
        E_GS = ground_state_energy(Ising(40, θ)); mine = results[(i-1)*M+1:i*M]
        for (j, r) in enumerate(first(first(mine)))
            e = [relative_energy(x[2][j], E_GS) for x in mine]
            push!(rows, (θ / π, p_2, replace(kind, "," => ""), D, r, mean(e), std(e) / √M))
        end
    end
    write_rows(joinpath(out, "hold.csv"), "theta,p_2,run,D,rounds,e,error", rows)
end
abspath(PROGRAM_FILE) == @__FILE__() && Dict("circuits" => circuits, "hold" => hold)[ARGS[1]](ARGS[2])
