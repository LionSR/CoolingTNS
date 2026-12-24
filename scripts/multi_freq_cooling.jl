# Multi-frequency cooling of the open transverse-field Ising chain
# H_S = J Σ Z_i Z_{i+1} + h Σ X_i, in the notation of arXiv:2503.24330.
# Protocol and parameter choice: docs/multi_frequency_cooling.md
#
#   julia --project=. scripts/multi_freq_cooling.jl --N 4 --g 0.1 --t 10 --n 100
#   julia --project=. scripts/multi_freq_cooling.jl --backend TN --N 10 --g 0.3 --t 2 --n 40 --M 4

using ArgParse
using CoolingTNS
using HDF5
using Printf
using Random
using Statistics

function parse_arguments(args)
    settings = ArgParseSettings(description="Multi-frequency cooling of the transverse-field Ising chain")
    @add_arg_table! settings begin
        "--backend"
            help = "ED (density matrix) or TN (MPS trajectories)"
            default = "ED"
        "--N"
            help = "system size"
            arg_type = Int
            default = 4
        "--J"
            arg_type = Float64
            default = 1.0
        "--h"
            arg_type = Float64
            default = -2.0
        "--coupling"
            help = "ZZ or YY exchanges single quasiparticles; XX conserves P_x and only moves pairs"
            default = "ZZ"
        "--g"
            help = "system-bath coupling"
            arg_type = Float64
            default = 0.1
        "--t"
            help = "mean cycle time; each cycle draws t_m uniformly from [0, 2t]"
            arg_type = Float64
            default = 10.0
        "--R"
            help = "number of detunings (default: min(N, 8))"
            arg_type = Int
        "--n"
            help = "number of cycles"
            arg_type = Int
            default = 100
        "--M"
            help = "number of independent runs, each with its own random detunings and times"
            arg_type = Int
            default = 1
        "--init"
            help = "initial state: product, theta or ground"
            default = "product"
        "--tau"
            help = "Trotter step (TN)"
            arg_type = Float64
            default = 0.1
        "--Dmax"
            help = "bond-dimension cap (TN)"
            arg_type = Int
            default = 48
        "--cutoff"
            arg_type = Float64
            default = 1e-8
        "--seed"
            help = "run m uses seed + m"
            arg_type = Int
            default = 1
    end
    return parse_args(args, settings; as_symbols=true)
end

"""Detunings `Δ_r = ε_{k_r}` on `R` evenly spaced modes of the open chain."""
function mode_detunings(J, h, N, R)
    1 <= R <= N || throw(ArgumentError("R must lie in 1:N, got R=$R for N=$N"))
    modes = obc_mode_energies_Jh(J, h, N)  # ascending
    return modes[[round(Int, r * (N + 1) / (R + 1)) for r in 1:R]]
end

simulation_parameters(::EDBackend, _) =
    create_sim_params(EDBackend(); sim_method=DensityMatrix(), evolution_method=ContinuousEvolution())
simulation_parameters(::TNBackend, a) =
    create_sim_params(TNBackend(); sim_method=MonteCarloWavefunction(), evolution_method=TrotterEvolution(),
                      Dmax=a[:Dmax], cutoff=a[:cutoff], tau=a[:tau])

max_bond_dimension(state::QuantumState{TNBackend}) = CoolingTNS.maxlinkdim(state.state)
max_bond_dimension(::QuantumState{EDBackend}) = 0

function cool(a)
    backend = CoolingTNS.get_backend(a[:backend])
    R = something(a[:R], min(a[:N], 8))
    ham = IsingParameters(a[:N], a[:J], a[:h])
    sim = simulation_parameters(backend, a)
    protocol = MultiFrequencyCouplingParameters(
        a[:coupling], a[:g], a[:n], a[:t], mode_detunings(a[:J], a[:h], a[:N], R);
        schedule=:random, randomize_times=true)
    problem = setup_problem(backend, ham, protocol, sim)

    e = zeros(a[:n] + 1, a[:M])          # relative energy, cycle × run
    D = zeros(Int, a[:n] + 1, a[:M])     # MPS bond dimension after the bath reset
    for m in 1:a[:M]
        Random.seed!(a[:seed] + m)
        state = setup_initial_state(problem, sim, a[:init], 0.0)
        function record(info)
            # Each t_m is new, so a cached ED U(t_m) is never reused and only holds memory.
            info.stage === :evolved && clear_ed_evolution_op_cache!()
            info.stage in (:initial, :updated) && (D[info.step, m] = max_bond_dimension(info.state))
        end
        result = run_cooling_multi_freq(problem, state, protocol, sim, ham; step_observer=record)
        e[:, m] = relative_energy.(result[RESULT_ENERGY], problem.e₀)
    end
    return (; e, D, E_GS=problem.e₀, detunings=protocol.delta_values)
end

function save(a, r)
    mkpath("Results")
    path = joinpath("Results", string("tfim_", join(("$k$(a[k])" for k in
        (:backend, :N, :J, :h, :coupling, :g, :t, :n, :M, :init, :Dmax, :tau, :cutoff, :seed)), "_"),
        "_R", length(r.detunings), ".h5"))
    h5open(path, "w") do file
        file["e"], file["D"], file["E_GS"], file["detunings"] = r.e, r.D, r.E_GS, r.detunings
        for (key, value) in a
            value === nothing || (attributes(file)[string(key)] = value)
        end
        attributes(file)["commit"] = readchomp(`git -C $(@__DIR__) describe --always --dirty`)
    end
    return path
end

function main(args)
    a = parse_arguments(args)
    r = cool(a)
    M = a[:M]
    @printf("\nE_GS/N = %.6f, detunings = %s\n", r.E_GS / a[:N], round.(r.detunings, digits=3))
    @printf("%6s %10s %10s %6s\n", "cycle", "e", "stderr", "max D")
    for n in unique([0:max(1, a[:n] ÷ 10):a[:n]; a[:n]])
        row = r.e[n + 1, :]
        @printf("%6d %10.4f %10.4f %6d\n", n, mean(row), M > 1 ? std(row) / sqrt(M) : NaN, maximum(r.D[n + 1, :]))
    end
    println("saved ", save(a, r))
    return r
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
