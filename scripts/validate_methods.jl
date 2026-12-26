# Trajectories (MCWF) against the density matrix as an MPO and against exact density matrices, for one and the same sequence of Δ_r and t_m.
#
#   julia -p 4 --project=. scripts/validate_methods.jl <N> <κ> <M> <D of the trajectories> <D of the MPO> <t>
#   julia -p 4 --project=. scripts/validate_methods.jl 20 0.0 64 8,16,32 32,64 5.0
#
# writes Results/validation/<N>_<κ>_<t>.csv with the columns method, D, trajectory, n, e. Exact density matrices run for N ≤ 4.
using Distributed
@everywhere using CoolingTNS, Random, LinearAlgebra
@everywhere BLAS.set_num_threads(1)
@everywhere function relative_energies(state, m, protocol, cycles, κ)
    E = cool!(state, m, protocol, Trotter(tau=0.4), cycles; noise=Depolarizing(κ)).E
    return relative_energy.(E, ground_state_energy(m))
end

function main(N, κ, M, Ds, Ds_MPO; t=5.0, n=100)
    g = 0.5 / t
    m = Ising(N, π / 3)
    ϵ_m, ϵ_M = CoolingTNS.band(m)
    protocol = ModulatedProtocol(exchange(m.h; sites=1:N); g, f=Constant(), t, Δ=equidistant_frequencies(ϵ_m, ϵ_M, ceil(Int, (ϵ_M - ϵ_m) * t / π) + 1), random_times=true)
    cycles = draw_cycles(Xoshiro(1), protocol, n)
    path = joinpath(mkpath("Results/validation"), "$(N)_$(κ)_$t.csv")
    open(path, "w") do io
        println(io, "# $m $protocol κ=$κ tau=0.4\nmethod;D;trajectory;n;e")
        record(method, D, k, e) = foreach(((j, x),) -> println(io, join((method, D, k, j - 1, x), ";")), enumerate(e))
        N ≤ 4 && record("exact", 0, 1, relative_energies(ExactDensity(m; initial=:mixed), m, protocol, cycles, κ))
        # each MPO has a worker of its own, or trajectories would wait behind it
        busy = workers()[1:length(Ds_MPO)]
        pool = CachingPool(setdiff(workers(), busy))
        MPOs = [@spawnat(w, @timed relative_energies(DensityOperator(m; initial=:mixed, truncation=Truncation(cutoff=1e-14, maxdim=D)), m, protocol, cycles, κ)) for (w, D) in zip(busy, Ds_MPO)]
        for D in Ds
            seconds = @elapsed runs = pmap(pool, 1:M) do k
                relative_energies(Trajectory(m; initial=:mixed, rng=Xoshiro(k), truncation=Truncation(cutoff=1e-9, maxdim=D)), m, protocol, cycles, κ)
            end
            foreach(((k, e),) -> record("trajectories", D, k, e), enumerate(runs))
            flush(io)
            println("trajectories D=$D: $(round(seconds; digits=1)) s")
        end
        for (D, job) in zip(Ds_MPO, MPOs)
            r = fetch(job)
            r isa Exception && throw(r)
            record("MPO", D, 1, r.value)
            println("MPO D=$D: $(round(r.time; digits=1)) s")
        end
    end
end
numbers(x) = parse.(Int, split(x, ","))
main(parse(Int, ARGS[1]), parse(Float64, ARGS[2]), parse(Int, ARGS[3]), numbers(ARGS[4]), numbers(ARGS[5]); t=parse(Float64, ARGS[6]))
