# Measurement-conditioned cooling

Use `feedback!` for a trajectory with the same gates, bath reset and physical
noise as `cool!`. Only the detuning is controlled. A policy sees a copy of the
completed history and a separate random generator. Preparation produces no
record. The physical bath projection precedes the classical bit errors. Even
for a subset coupling, the reset still visits the entire interleaved bath.
Only the sites coupled in that cycle enter the report.

```julia
using CoolingTNS, Random
m = Ising(8)
p = ModulatedProtocol(exchange(m.h; sites=1:8); g=0.4, f=Constant(), t=2, Δ=2:6)
cycles = draw_cycles(Xoshiro(7), p, 2)
ψ = Trajectory(m; initial=[1, -1], rng=Xoshiro(8))
policy(history, rng) = isempty(history) ? 5 : (any(last(history).bits) ? 4 : 5)
run = feedback!(ψ, m, p, Trotter(tau=0.2), cycles, policy;
                readout=0.05, readout_rng=Xoshiro(9), policy_rng=Xoshiro(10))
```

The example policy illustrates the interface. To train and test a controller,
run the following from the repository root.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl feedback
julia --project=. -p 4
```

```julia
using Distributed
@everywhere using LinearAlgebra
@everywhere BLAS.set_num_threads(1)
@everywhere include("scripts/feedback.jl")
import .FeedbackBenchmark as FB
for η in (0.0, 0.05, 0.5)
    @show η FB.oracle(3; readout=η)
end
mkpath("Results")
model = open("Results/feedback100.csv", "w") do io
    FB.benchmark(100; io, Mtrain=40, train_D=16, train_tau=0.2,
                 checks=[(8,0.2,128), (16,0.2,256), (32,0.2,64), (32,0.1,32), (48,0.2,24)])
end
# Lower-variance paired differences. Use every seed, including zero differences.
for (D, tau) in ((16,0.2), (32,0.2), (48,0.2), (32,0.1))
    gains = pmap(10000:10255) do seed
        FeedbackBenchmark.conditional_gain(100, D, tau, seed, model)
    end
    @show D tau FB.estimate(gains)
end
```

For a short check use `FB.benchmark(3; Mtrain=8, checks=[(16,0.2,8)])`.
Time a trajectory before scaling. The CSV contains total energies after each
cycle, the first report in site order, the action pair and the final bond
dimension. Diagnostics on stderr include the fitted coefficients, training
time, circuit resources and paired estimates. Use a fresh output path per run.

## Comparison

The open Ising chain starts in the highest field product state. Every arm uses
two constant exchange cycles of duration 2 with g = 0.4, one bath spin per
site, no rest and no gate errors. Each cycle has ceil(2/tau) steps. After
merging adjoining bond layers, the two cycles together use 8 ceil(2/tau) + 4
parallel two-spin rounds and 2N bath measurements and resets. At a given step
size the detuning changes only phases. This comparison excludes hardware
feedback latency and training cost from the circuit budget.

For every training seed (starting at 1000), score all 25 detuning pairs from
2 through 6. The best sample mean selects both blind actions. Keep its first
action for all arms. With the same data, regress final energy per site on an
intercept, reported excitation fraction, its square, and the fraction of
adjacent bits that disagree. Minimize mean squared error plus 0.001 times the
squared slopes separately for each second action. At deployment take the
lowest predicted cost. No energy measurement enters the decision.

Freeze the fit and replay common test seeds (starting at 10000) across arms,
bond caps and steps. Pair adjacent seeds and exchange their reports for the
shuffled arm. This preserves the action histogram exactly. The random arm
draws the second action uniformly. The two noisy arms apply the frozen policy
at 5% and 50% bit error. A frozen policy can lose to blind at 50% even though
the optimal policy with uninformative reports equals blind.

Positive gain is (blind energy − feedback energy)/N. Uncertainties use the
standard error across independent pair averages. For a fixed fit the optional
conditional estimator averages out the last measurement on the joint MPS.
It uses one first record per seed, and skips identical continuations. It
targets the pre-reset expectation, so finite compression after measurement
can also contribute to differences with sampled energies. Check both bond
dimension and step size. Changing the step size changes the digitized circuit.
This two-cycle objective does not measure a stationary energy or cooling rate.

For small N, `FB.oracle` projects the joint ED state on bath field eigenstates
and mixes unnormalised contributions by report likelihood. It minimizes the
total energy over all first actions and either a fixed, full-record or
count-conditioned second action. This oracle is separate from regression.
