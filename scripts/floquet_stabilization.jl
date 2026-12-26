# Does cooling hold the Floquet vacuum of a kicked Ising chain against gate errors for many periods?
#
#   julia --project=. scripts/floquet_stabilization.jl <F_2> <JT> [N] [trajectories] [Dmax] > out.csv
#
# One period is X(hT/2) ZZ(JT) X(hT/2) with hT = π/4. `e` is the relative energy of the Floquet Hamiltonian: 0 in the
# vacuum of its modes, 1 at infinite temperature. The strong cycle has two periods with gT = π/4. It swaps in a product
# state: without noise its steady state has the `e` of the best uniform product state. The weak cycle has five periods
# with gT = 0.25. The corrected cycle is the strong one, then a rotation and one period with free angles that prepare the
# correlated state from what the strong cycle leaves.
using CoolingTNS, LinearAlgebra, Random, Statistics
using CoolingTNS: majorana_hamiltonian, majorana_covariance
BLAS.set_num_threads(1)

kicked(N, JT, hT) = Ising(N; J=JT, h=-hT)
"""`K` of the Floquet Hamiltonian `½ Σ_ab K_ab (i γ_a γ_b)`. The period is palindromic, so the sign convention drops out."""
function floquet_hamiltonian(m)
    K_X, K_Z = majorana_hamiltonian(kicked(m.N, 0.0, -m.h)), majorana_hamiltonian(kicked(m.N, m.J, 0.0))
    return real(log(exp(K_X) * exp(2K_Z) * exp(K_X))) / 2
end
function relative_floquet_energy(state, K)
    E_GS = -sum(filter(>(0), eigvals(Hermitian(im * K))))
    return 1 - sum(K .* majorana_covariance(state)) / (2 * E_GS)
end

const METHOD = FixedPhases(1.0)
protocol(g, Δ, periods) = Protocol(:ZZ; g, t=float(periods), Δ=[Δ], random_times=false)
# Without the bath a period has two rounds of two-spin gates in place of three.
without_bath((; p_1, p_2)::GateErrors) = GateErrors(p_1, 2p_2 / 3)
evolve_free!(state, m, noise) = cool!(state, m, protocol(0.0, 1.0, 1), METHOD, [(1.0, 1.0)]; noise=without_bath(noise))
cooling_cycle!(state, m, noise; g, periods) = cool!(state, m, protocol(g, π / 2, periods), METHOD, [(π / 2, float(periods))]; noise)

new_state(m, initial, k, D) = Trajectory(m; initial, rng=Xoshiro(k), truncation=Truncation(maxdim=D))
noiseless_e(m, K, initial, preparation) =
    (state = new_state(m, initial, 1, 32); foreach(p -> evolve_free!(state, p, GateErrors(0.0, 0.0)), preparation); relative_floquet_energy(state, K))

"""Lowest noiseless `e` of the states `f(x)`, by coordinate descent."""
function optimise(f, x)
    y, step = f(x), 0.3
    while step > 1e-3
        trials = [setindex!(copy(x), x[i] + s, i) for i in eachindex(x) for s in (step, -step)]
        values = f.(trials)
        minimum(values) < y ? ((y, i) = findmin(values); x = trials[i]) : (step /= 2)
    end
    return x, y
end

function main(F_2, JT, N=10, M=200, D=32; periods=50, every=10)
    noise = GateErrors(1.5 * (1 - F_2) / 5, (1 - F_2) / 1.6 + 2.5e-4)
    m = kicked(N, JT, π / 4)
    K = floquet_hamiltonian(m)
    # Product state cos|0⟩ + sin e^{iφ}|1⟩ on every spin, and |X⟩ after one period with free angles.
    spin(x) = ComplexF64[cos(x[1]/2), sin(x[1]/2) * cis(x[2])]
    product, e_product = argmin(last, [optimise(x -> noiseless_e(m, K, spin(x), []), [π / 2, φ]) for φ in (0.1, 3.0)])
    variational, e_variational = argmin(last, [optimise(x -> noiseless_e(m, K, spin([π / 2, φ]), [kicked(N, x...)]), [s * 0.2, 0.4]) |> r -> ((φ, r[1]), r[2])
                                               for φ in (0.0, π) for s in (-1, 1)])
    println(stderr, "F_2=$F_2 JT=$JT N=$N: noiseless e of the product state $(round(e_product; digits=4)), of one variational period $(round(e_variational; digits=4))")

    correct!(state, x, noise) = (evolve_free!(state, kicked(N, 0.0, x[1]), GateErrors(noise.p_1, 0.0)); evolve_free!(state, kicked(N, x[2], x[3]), noise))
    quiet = GateErrors(0.0, 0.0)
    function corrected_e(x)
        state = new_state(m, :mixed, 1, 32)
        cooling_cycle!(state, m, quiet; g=π / 4, periods=2)
        correct!(state, x, quiet)
        return relative_floquet_energy(state, K)
    end
    correction, e_corrected = argmin(last, [optimise(corrected_e, [a, b, 0.75]) for a in (-0.8, -0.4) for b in (-0.2, 0.2)])
    println(stderr, "noiseless e of the corrected cycle $(round(e_corrected; digits=4)), angles $(round.(correction; digits=3))")

    start_product = (spin(product), [])
    start_variational = (spin([π / 2, variational[1]]), [kicked(N, variational[2]...)])
    free(state) = evolve_free!(state, m, noise)
    function run(start, k, step!)          # `step!(state, n)` advances and returns the number of periods
        initial, preparation = start
        state = new_state(m, initial, k, D)
        foreach(p -> evolve_free!(state, p, noise), preparation)
        n, out = 0, [(0, relative_floquet_energy(state, K))]
        while n < periods
            n += step!(state, n)
            push!(out, (n, relative_floquet_energy(state, K)))
        end
        return out
    end
    always(state, n) = (cooling_cycle!(state, m, noise; g=π / 4, periods=2); 2)
    weak(state, n) = (cooling_cycle!(state, m, noise; g=0.25, periods=5); 5)
    corrected(state, n) = (always(state, n); correct!(state, correction, noise); 3)
    never(state, n) = (free(state); 1)
    sometimes(state, n) = n % every == every - 2 ? always(state, n) : never(state, n)
    arms = ["free, product" => (start_product, never), "free, variational" => (start_variational, never),
            "strong, mixed" => ((:mixed, []), always), "weak, mixed" => ((:mixed, []), weak),
            "corrected, mixed" => ((:mixed, []), corrected),
            "strong every $every, variational" => (start_variational, sometimes)]
    println("arm;n;e;stderr")
    for (name, (start, step!)) in arms
        runs = [run(start, k, step!) for k in 1:M]
        for j in eachindex(runs[1])
            e = [r[j][2] for r in runs]
            println(join((name, runs[1][j][1], mean(e), std(e) / √M), ";"))
        end
    end
end
main(parse.(Float64, ARGS[1:2])..., parse.(Int, ARGS[3:end])...)
