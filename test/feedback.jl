module FeedbackTests
include("common.jl")
include("../scripts/feedback.jl")
import .FeedbackBenchmark as FB
import CoolingTNS as C

@testset "Recording preserves the physical trajectory" begin
    m = Ising(3)
    method = Trotter(tau=0.2)
    for p in (Protocol(:XX; g=0.5, Δ=[2, 4], t=0.5),
              ModulatedProtocol([exchange(m.h; sites=[3, 1]), exchange(m.h; sites=[2])];
                                g=0.5, Δ=[2, 4], t=0.6, f=Constant(), sequential=true))
        cycles = draw_cycles(Xoshiro(42), p, 3)
        actions = p isa Protocol ? first.(cycles) : [c.Δ for c in cycles]
        state() = Trajectory(m; initial=MINUS, rng=Xoshiro(12))
        noise = PulseErrors(0.02)
        blind = state()
        reference = cool!(blind, m, p, method, cycles; noise)
        function replay(readout)
            ψ = state()
            seen = []
            function policy(history, rng)
                push!(seen, copy(history))
                rand(rng, 7)
                a = actions[length(history)+1]
                empty!(history)  # must not mutate the log
                return a
            end
            run = feedback!(ψ, m, p, method, cycles, policy; noise, readout,
                            readout_rng=Xoshiro(9), policy_rng=Xoshiro(11))
            @test seen == [run.history[1:k] for k in 0:2]
            @test run.E ≈ reference.E atol=1e-11
            @test rand(copy(ψ.rng)) == rand(copy(blind.rng))
            return run.history
        end
        true_record, flipped = replay(0.0), replay(1.0)
        for (x, y) in zip(true_record, flipped)
            @test x.bits == map(!, y.bits)
        end
        if p isa ModulatedProtocol
            @test [x.sites for x in true_record] == [(1,3), (2,), (1,3)]
        end
        @test_throws ArgumentError feedback!(state(), m, p, method, cycles, (h,r) -> 99)
        ψ = state()
        @test_throws ArgumentError feedback!(ψ, m, p, method, cycles, (h,r) -> 2; policy_rng=ψ.rng)
    end
end

@testset "Report precedes the next action" begin
    m, p = FB.setup(3)
    cycles = draw_cycles(Xoshiro(2), p, 2)
    function run(error)
        state = Trajectory(m; initial=MINUS, rng=Xoshiro(12))
        policy(h, rng) = isempty(h) ? 5 : (only(h).bits[1] ? 3 : 4)
        feedback!(state, m, p, Trotter(tau=0.2), cycles, policy;
                  readout=error, readout_rng=Xoshiro(1), policy_rng=Xoshiro(2))
    end
    x, y = run(0.0), run(1.0)
    @test x.history[1].Δ == y.history[1].Δ == 5
    @test x.E[2] ≈ y.E[2]
    @test x.history[2].Δ != y.history[2].Δ
end

@testset "Bath projection sums to the reset channel" begin
    m, p = FB.setup(3)
    c, method = C.bath(p), Trotter(tau=0.2)
    cycle = FB.cycle(p, 5)
    for noise in (Noiseless(), PulseErrors(0.03), KrausErrors(reset=0.1))
        state = ExactDensity(m; initial=MINUS)
        reference = deepcopy(state)
        C.interact!(state, c, method, C.circuits(state, m, p, method, noise), cycle, noise)
        branches = FB.project(state.ρ, c, m.N)
        cool!(reference, m, p, method, [cycle]; noise)
        @test sum(branches) ≈ reference.ρ atol=1e-11
        @test minimum(eigmin(Hermitian(σ)) for σ in branches) >= -1e-12
    end
end

@testset "Two-cycle digitized control" begin
    for (η, full, bycount) in ((0.0, -1.1687392940, -1.1579528771),
                               (0.05, -1.1309110557, -1.1038971318),
                               (0.5, -1.0590102696, -1.0590102696))
        e = FB.oracle(3; readout=η)
        @test e.blind ≈ -1.0590102696 atol=1e-9
        @test e.full ≈ full atol=1e-9
        @test e.bycount ≈ bycount atol=1e-9
    end

    # Freeze a small fit and evaluate exactly the same decision on each ED report.
    fit = FB.fit(3, 16, 0.2, 1000:1007)
    @test all(isfinite, fit.W)
    η = 0.05
    S = FB.exact(3; readout=η)[findfirst(==(fit.d), fit.grid)]
    action(x) = FB.select_action(fit, ntuple(i -> isodd(x >> (i-1)), 3))
    target = sum(S[x+1, findfirst(==(action(x)), fit.grid)] for x in 0:7)
    runs = [FB.trial(3, 16, 0.2, s, FB.learned(fit); readout=η) for s in 10000:10255]
    @test all(r -> r.action == FB.select_action(fit, r.bits), runs)
    result = FB.estimate([r.E for r in runs])
    @info "Two-cycle trajectory minus ED" difference=result.value-target se=result.se
    @test abs(result.value - target) < 5 * result.se + 1e-9
    # Force distinct continuations to exercise both joint-state contractions.
    control = merge(fit, (; a=2.0, W=repeat([0.0 0.0 0.0 0.0 -1.0], 4, 1)))
    gain = FB.conditional_gain(3, 16, 0.2, 11000, control)
    @test isfinite(gain) && abs(gain) <= 2 * (2 + 2/3)
    pair = FB.evaluate_pair(3, 16, 0.2, 11000, fit)
    @test [r.feedback.action for r in pair] == reverse([r.shuffled.action for r in pair])
end
end
