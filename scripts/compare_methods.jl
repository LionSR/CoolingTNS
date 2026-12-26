# Which protocol cools the free Ising chain best with the same gates? Exact maps of a small chain.
#
#   julia -p 8 --project=. scripts/compare_methods.jl <N> <θ/π>      # writes Results/compare_methods/<N>_<θ/π>.csv
#
# Every protocol of src/published.jl uses the exchange coupling, once with one bath spin per site and once with a
# single one that couples to a random site in every cycle.
# Every spin has the error p_2 = 1 - F_2 per round of parallel two-spin gates and p_1 = p_2 / 10 per layer of rotations.
# A step takes two rounds for the bonds and two for the exchange. For all protocols the same grid
# of coupling angles, cycle times t and Trotter steps tau is scanned. Columns:
#   rounds    rounds of two-spin gates per cycle
#   e         steady state
#   e_100, e_300    after cycles with 100 and 300 rounds in total, from the maximally mixed state
#   relaxation      rounds in which the slowest mode decays by 1/e
using Distributed
@everywhere using CoolingTNS, LinearAlgebra, Random
@everywhere begin
    using CoolingTNS: mean_cycles, schedule, product_density
    BLAS.set_num_threads(1)

    # Looked up by name on every process, because functions with keyword arguments cannot be sent.
    const PROTOCOLS = Dict(
        "multi_frequency" => multi_frequency,
        "multi_frequency, fixed t" => (m, V; x...) -> multi_frequency(m, V; random_times=false, x...),
        "single_frequency" => single_frequency,
        "step_filtered" => step_filtered,
        "gaussian_filtered" => (m, V; x...) -> gaussian_filtered(m, V; random_frequencies=false, x...),
        "gaussian_filtered, random Δ" => (m, V; x...) -> gaussian_filtered(m, V; random_frequencies=true, x...),
        "band_filtered" => band_filtered,
        "band_filtered, rewound" => (m, V; x...) -> band_filtered(m, V; rewind=true, x...))
    const COUPLINGS = Dict("exchange" => m -> exchange(m.h; sites=1:m.N),
                           # one ancilla, coupled to a random site in every cycle
                           "exchange, one ancilla" => m -> [exchange(m.h; sites=[i]) for i in 1:m.N])
    const NODES = 6            # for the random cycle time

    """Mean number of rounds of two-spin gates in a cycle."""
    function rounds_per_cycle(p, method)
        cycles = only(mean_cycles(p; nodes=NODES))
        return sum(w * sum(layer.rounds for layer in schedule(Noiseless(), method, p, cycle)) for (cycle, w) in cycles) / sum(last, cycles)
    end

    function measure(m, name, coupling, p_2, angle, t, tau)
        protocol, method = PROTOCOLS[name](m, COUPLINGS[coupling](m); angle, t), Trotter(; tau)
        ℰ = CoolingMap(m, protocol, method; noise=GateErrors(p_2 / 10, p_2), nodes=NODES)
        rounds = rounds_per_cycle(protocol, method)
        H, E_GS = assemble(H_S(m), m.N), ground_state_energy(m)
        e(ρ) = relative_energy(real(tr(H * ρ)), E_GS)
        (; ρ, α) = steady_state(ℰ; tol=1e-6)
        after(ρ, n) = foldl((ρ, _) -> ℰ(ρ), 1:n; init=ρ)
        n_100, n_300 = floor(Int, 100 / rounds), floor(Int, 300 / rounds)
        ρ_100 = after(product_density(:mixed, m.N), n_100)
        return (; rounds, e=e(ρ), e_100=e(ρ_100), e_300=e(after(ρ_100, n_300 - n_100)), relaxation=rounds / α)
    end
end

"""`e` of the best product state with all spins at the same angle to the field, the sign alternating with the bonds."""
function product_state((; N, J, h)::Ising, E_GS)
    s = min(1.0, N * abs(h) / (2(N - 1) * abs(J)))
    return 1 - ((N - 1) * abs(J) * (1 - s^2) + N * abs(h) * s) / -E_GS
end

function main(N, θ; p_2=(3e-4, 1e-3, 3e-3), angles=(0.5, 1.0, 1.5, 2.0), ts=(2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0), taus=(0.5, 1.0, 1.5))
    m = Ising(N, θ * π)
    points = shuffle(Xoshiro(1), vec(collect(Iterators.product(keys(PROTOCOLS), keys(COUPLINGS), p_2, angles, ts, taus))))
    results = pmap(x -> measure(m, x...), points)
    open(joinpath(mkpath("Results/compare_methods"), "$(N)_$θ.csv"), "w") do io
        println(io, "# best product state: e = ", product_state(m, ground_state_energy(m)))
        println(io, "protocol;coupling;p_2;angle;t;tau;", join(keys(first(results)), ";"))
        foreach(((x, r),) -> println(io, join((x..., r...), ";")), zip(points, results))
    end
end
isempty(ARGS) || main(parse(Int, ARGS[1]), parse(Float64, ARGS[2]))
