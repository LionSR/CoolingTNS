# Include on every worker, then call FeedbackBenchmark.benchmark (see docs).
module FeedbackBenchmark
using CoolingTNS, Distributed, LinearAlgebra, Random, Statistics
using CoolingTNS: ModulatedCycle, bath, bath_states, circuits, interact!, one_cycle, schedule

function setup(N)
    m = Ising(N)
    p = ModulatedProtocol(exchange(m.h; sites=1:N); g=0.4, f=Constant(), t=2, Δ=2:6)
    return m, p
end
cycle(p, Δ) = ModulatedCycle(1, Δ, p.t, 0.0)
fixed(d, a) = (history, rng) -> isempty(history) ? d : a

# Same fixed costs for every action. Energy is a training label or a diagnostic only.
function trajectory(m, D, seed)
    return Trajectory(m; initial=[1, -1], truncation=Truncation(maxdim=D, cutoff=1e-12),
                       rng=Xoshiro(4seed))
end

function trial(N, D, tau, seed, policy; readout=0.0)
    m, p = setup(N)
    state = trajectory(m, D, seed)
    cycles = fill(cycle(p, first(p.Δ)), 2)
    result = feedback!(state, m, p, Trotter(; tau), cycles, policy;
                       readout, readout_rng=Xoshiro(4seed + 1), policy_rng=Xoshiro(4seed + 2))
    return (; bits=result.history[1].bits, action=result.history[2].Δ,
            E1=result.E[2], E=result.E[3], bond=bond_dimension(state))
end

function features(bits)
    x = count(identity, bits) / length(bits)
    walls = count(i -> bits[i] != bits[i+1], 1:length(bits)-1)
    return [1.0, x, x^2, walls / (length(bits)-1)]
end

# One output per action, trained on the same trajectories used to choose the blind pair.
function fit(N, D, tau, seeds; λ=0.001)
    _, p = setup(N)
    jobs = collect(Iterators.product(seeds, p.Δ))
    samples = pmap(vec(jobs)) do (seed, d)
        runs = [trial(N, D, tau, seed, fixed(d, a)) for a in p.Δ]
        @assert all(r -> r.bits == first(runs).bits, runs)
        (; x=features(first(runs).bits), y=[r.E / N for r in runs])
    end
    rows = reshape(samples, size(jobs))
    scores = [mean(r.y[j] for r in rows[:,i]) for i in eachindex(p.Δ), j in eachindex(p.Δ)]
    i, j = Tuple(argmin(scores))
    X = stack([r.x for r in rows[:,i]])'
    Y = stack([r.y for r in rows[:,i]])'
    W = (X' * X + length(seeds) * λ * Diagonal([0, 1, 1, 1])) \ (X' * Y)
    return (; d=p.Δ[i], a=p.Δ[j], W, grid=p.Δ, scores)
end

select_action(fit, bits) = fit.grid[argmin(fit.W' * features(bits))]
learned(fit) = (history, rng) -> isempty(history) ? fit.d : select_action(fit, only(history).bits)

# The last report cannot affect the two-cycle objective. Evaluate H_S on the
# joint state just before that measurement, integrating out its Born noise.
function conditional_gain(N, D, tau, seed, fit)
    m, p = setup(N)
    method = Trotter(; tau)
    state = trajectory(m, D, seed)
    run = feedback!(state, m, p, method, [cycle(p, fit.d)], learned(fit);
                    readout_rng=Xoshiro(4seed + 1), policy_rng=Xoshiro(4seed + 2))
    a = select_action(fit, only(run.history).bits)
    a == fit.a && return 0.0
    function continuation(Δ)
        ψ = deepcopy(state)
        circuit = circuits(ψ, m, p, method, Noiseless())
        interact!(ψ, bath(p), method, circuit, cycle(p, Δ), Noiseless())
        normalize!(ψ.chain)
        return energy(ψ, m)
    end
    return (continuation(fit.a) - continuation(a)) / N
end

# Swap reports within independent pairs. Each pair has identical action counts in
# the feedback and shuffled arms. The unit for estimating uncertainty is the pair.
function evaluate_pair(N, D, tau, seed, fit)
    run(s, policy; readout=0.0) = trial(N, D, tau, s, policy; readout)
    feedback = [run(s, learned(fit)) for s in (seed, seed+1)]
    random = (history, rng) -> isempty(history) ? fit.d : rand(rng, fit.grid)
    return map(1:2) do i
        s = seed + i - 1
        blind = run(s, fixed(fit.d, fit.a))
        shuffled = run(s, fixed(fit.d, select_action(fit, feedback[3-i].bits)))
        @assert blind.bits == feedback[i].bits == shuffled.bits
        (; seed=s, blind, feedback=feedback[i], shuffled, random=run(s, random),
           noisy=run(s, learned(fit); readout=0.05), uninformative=run(s, learned(fit); readout=0.5))
    end
end

function estimate(x)
    (; value=mean(x), se=std(x) / sqrt(length(x)))
end
function summarize(pairs, N, io)
    density(arm) = [mean(getproperty(row, arm).E for row in pair) / N for pair in pairs]
    for arm in (:blind, :feedback, :shuffled, :random, :noisy, :uninformative)
        println(io, arm, " E/N ", estimate(density(arm)), " gain vs blind ",
                estimate(density(:blind) - density(arm)))
    end
    println(io, "shuffled minus feedback ", estimate(density(:shuffled) - density(:feedback)))
end

"""Train once, freeze all parameters and replay paired seeds across (D, tau, M)."""
function benchmark(N; train_D=16, train_tau=0.2, Mtrain=40,
                   checks=[(16, 0.2, 32)], io=stdout, diagnostics=stderr)
    2 <= N && 1 <= Mtrain <= 9000 || throw(ArgumentError("check N and training sample count"))
    fit_time = @elapsed begin
        model = fit(N, train_D, train_tau, 1000:999+Mtrain)
    end
    println(diagnostics, "training ", (; N, train_D, train_tau, Mtrain, fit_time, model))
    _, p = setup(N)
    println(io, "N,D,tau,seed,arm,first,second,report1,E1,E2,final_bond")
    for (D, tau, M) in checks
        iseven(M) && M >= 4 || throw(ArgumentError("need at least two complete pairs"))
        layers = schedule(Noiseless(), Trotter(; tau), p, cycle(p, model.d))
        println(diagnostics, "per trajectory ", (; D, tau, M, time=2 * p.t, measurements=2N, resets=2N,
                                    rounds=2 * sum(l.rounds for l in layers)))
        pairs = pmap(10000:2:9999+M) do seed
            evaluate_pair(N, D, tau, seed, model)
        end
        for pair in pairs, row in pair, arm in (:blind, :feedback, :shuffled, :random, :noisy, :uninformative)
            r = getproperty(row, arm)
            println(io, join((N, D, tau, row.seed, arm, model.d, r.action, join(Int.(r.bits)), r.E1, r.E, r.bond), ','))
        end
        flush(io)
        summarize(pairs, N, diagnostics)
    end
    return model
end

# Small-system reference. Project the joint ED density on bath eigenstates.
# The fastest bath bit belongs to the first site. Keep branches unnormalised.
function project(ρ, c, N)
    v = bath_states(c)
    return map(0:2^N-1) do x
        b = foldl(kron, (v[1 + ((x >> i) & 1)] for i in N-1:-1:0))
        P = kron(b', Matrix{ComplexF64}(I, 2^N, 2^N))
        P * ρ * P'
    end
end

"""Total energy contributions indexed by first report and second action, for each first action."""
function exact(N; tau=0.2, readout=0.0)
    m, p = setup(N)
    method, c = Trotter(; tau), bath(p)
    H = assemble(H_S(m), N)
    circuit = circuits(ExactDensity(m), m, p, method, Noiseless())
    maps = [one_cycle(Noiseless(), N, c, method, circuit(cycle(p, a))..., 1.0) for a in p.Δ]
    reports = collect(0:2^N-1)
    likelihood(x, y) = (k = count_ones(x ⊻ y); readout^k * (1-readout)^(N-k))
    C = [likelihood(x,y) for y in reports, x in reports]
    return map(p.Δ) do d
        state = ExactDensity(m; initial=[1, -1])
        interact!(state, c, method, circuit, cycle(p, d), Noiseless())
        branches = project(state.ρ, c, N)
        C * [real(tr(H * channel(σ))) for σ in branches, channel in maps]
    end
end

function oracle(N; kwargs...)
    scores = exact(N; kwargs...)
    counts = [Int(count_ones(x) == k) for k in 0:N, x in 0:2^N-1]
    best(S) = sum(minimum(S; dims=2))
    return (; blind=minimum(minimum(sum(S; dims=1)) for S in scores),
            full=minimum(best(S) for S in scores), bycount=minimum(best(counts*S) for S in scores))
end

end
