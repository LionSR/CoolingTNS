# parameter_types.jl already included by CoolingTNS.jl

# Legacy functions removed - use setup_common_parameters and dispatch instead

function setup_common_parameters(parsed_args)
    N = parsed_args["N"]
    problem = parsed_args["problem"]
    
    # Create proper HamiltonianParameters struct
    # Get boundary condition
    bc_str = get(parsed_args, "bc", "open")
    bc = Symbol(bc_str)
    
    if problem == "Ising"
        ham_params = IsingParameters(N, parsed_args["J"], parsed_args["h"], bc)
    elseif problem == "niIsing"
        ham_params = NiIsingParameters(N, parsed_args["J"], parsed_args["hx"], parsed_args["hz"], bc)
    elseif problem == "Rydberg"
        # Add default Rydberg parameters if needed
        Ω = get(parsed_args, "Omega", 1.0)
        Δ = get(parsed_args, "Delta", 0.0)
        V = get(parsed_args, "V", 1.0)
        ham_params = RydbergParameters(N, Ω, Δ, V, bc)
    else
        error("Unknown problem type: $problem")
    end
    
    # Generate ham_name using the HamiltonianParameters method
    ham_name = hamiltonian_name(ham_params)

    # Create proper CouplingParameters struct
    coupling_params = BasicCouplingParameters(
        parsed_args["coupling"],
        parsed_args["g"],
        parsed_args["steps"],
        parsed_args["te"],
        get(parsed_args, "delta", nothing)
    )

    return problem, ham_params, ham_name, coupling_params
end

"""
    create_sim_params(backend::CoolingBackend; sim_method=nothing, evolution_method=nothing, kwargs...)

Create UnifiedSimulationParameters with intelligent defaults based on backend.
"""
function create_sim_params(backend::CoolingBackend; 
                          sim_method=nothing, 
                          evolution_method=nothing, 
                          kwargs...)
    # Use defaults if not specified
    sim_method = isnothing(sim_method) ? default_simulation_method(backend) : sim_method
    evolution_method = isnothing(evolution_method) ? default_evolution_method(backend) : evolution_method
    
    # Use direct constructor with dispatch
    return UnifiedSimulationParameters(sim_method, evolution_method; kwargs...)
end

"""
    create_sim_params_from_args(parsed_args)

Construct `UnifiedSimulationParameters` from command-line arguments parsed by
[`parse_commandline`](@ref). This is the single translation from CLI strings and
integer noise units to the typed simulation-parameter object.
"""
function create_sim_params_from_args(parsed_args)
    backend = get_backend(parsed_args["backend"])
    return create_sim_params(
        backend;
        sim_method=get_sim_method(parsed_args["sim_method"]),
        evolution_method=get_evolution_method(parsed_args["evolution_method"]),
        Dmax=parsed_args["Dmax"],
        cutoff=parsed_args["cutoff"],
        tau=parsed_args["tau"],
        pe=parsed_args["peInt"] * 1e-3,
        n_trajectories=parsed_args["n_trajectories"],
    )
end

function mean_last_window(list, window_size)
    return mean(list[max(1, end-window_size+1):end])
end

"""
    relative_energy(E, E_GS) -> Float64

Relative energy figure of merit used in the paper:

    e = |(E - E_GS)/E_GS|.

Here `E_GS` is the (non-degenerate) ground state energy of the system Hamiltonian.
The inputs can be either total energies or energy densities, as long as `E` and
`E_GS` use the same normalization.

Returns `NaN` if `E_GS == 0`.
"""
function relative_energy(E, E_GS)
    iszero(E_GS) && return NaN
    return abs((E - E_GS) / E_GS)
end

"""
Top-level HDF5 group containing the canonical parsed command-line arguments.
"""
const HDF5_PARSED_ARGS_GROUP = "parsed_args"

function _write_hdf5_dataset_unless_present(parent, key::AbstractString, value)
    key in keys(parent) && return false
    write(parent, key, value)
    return true
end

function _create_hdf5_group_or_error(file, group_name::AbstractString)
    group_name in keys(file) &&
        error("Cannot write parsed command-line metadata group '$group_name'; a result dataset already uses that top-level name.")
    return create_group(file, group_name)
end

function _assert_hdf5_result_keys_available(result)
    for key in keys(result)
        string(key) == HDF5_PARSED_ARGS_GROUP &&
            error("Cannot write result dataset '$(HDF5_PARSED_ARGS_GROUP)'; that top-level HDF5 name is reserved for parsed command-line metadata.")
    end
    return nothing
end

function save_results(filename, result, e₀, ham_name, parsed_args)
    _assert_hdf5_result_keys_available(result)

    directory = "Results"
    mkpath(directory)
    h5open(joinpath(directory, "$(filename).h5"), "w") do file
        write(file, "e₀", e₀)
        for (key, value) in result
            write(file, string(key), value)
        end
        write(file, "ham_name", ham_name)

        # /parsed_args is the canonical configuration namespace. Top-level
        # mirrors are kept only for legacy readers and skipped on collisions.
        parsed_args_group = _create_hdf5_group_or_error(file, HDF5_PARSED_ARGS_GROUP)
        for (key, value) in parsed_args
            arg_key = string(key)
            write(parsed_args_group, arg_key, value)
            _write_hdf5_dataset_unless_present(file, arg_key, value)
        end
    end
    println("Data saved to $(filename) with Hamiltonian information and argparse variables")
end

"""Filename token for the backend: `TN` or `ED`."""
filename_backend_token(::TNBackend) = "TN"
filename_backend_token(::EDBackend) = "ED"

"""Filename token for the simulation method: `DM` or `MC`."""
filename_sim_method_token(::DensityMatrix) = "DM"
filename_sim_method_token(::MonteCarloWavefunction) = "MC"

"""Default `Dmax`, omitted from filenames so that default TN runs stay short."""
const FILENAME_DEFAULT_DMAX = 100

"""Bond-dimension suffix; ED filenames never carry one."""
filename_dmax_suffix(::EDBackend, ::Int) = ""
filename_dmax_suffix(::TNBackend, Dmax::Int) =
    Dmax == FILENAME_DEFAULT_DMAX ? "" : "Dmax$(Dmax)"

"""Trotter-step suffix; continuous-evolution filenames never carry one."""
filename_tau_suffix(::ContinuousEvolution, ::Float64) = ""
filename_tau_suffix(::TrotterEvolution, tau::Float64) = "tau$(tau)"

"""
    _filename_ham_group(ham_params) -> String

Hamiltonian group of a result filename, e.g. `HamIsingJ1.0h1.0`. Contains no
underscores, because underscores separate the three filename groups.
"""
_filename_ham_group(ham_params::HamiltonianParameters) = "Ham$(hamiltonian_name(ham_params))"

"""
    _filename_sim_group(sim_params, backend) -> String

Simulation group of a result filename, e.g. `SimTNDM`, plus the conditional
`Dmax`, `tau`, and `pe` suffixes. Shared by every `create_filename` method so
that the single-Δ and multi-Δ names cannot drift apart.
"""
function _filename_sim_group(sim_params::UnifiedSimulationParameters, backend::CoolingBackend)
    sim_group = "Sim" * filename_backend_token(backend) *
                filename_sim_method_token(sim_params.sim_method)

    sim_group *= filename_dmax_suffix(backend, sim_params.Dmax)
    sim_group *= filename_tau_suffix(sim_params.evolution_method, sim_params.tau)

    if sim_params.pe > 0
        pe_int = Int(round(sim_params.pe * 1000))
        sim_group *= "pe$(pe_int)"
    end

    return sim_group
end

function create_filename(
    ham_params::HamiltonianParameters,
    coupling_params::MultiFrequencyCouplingParameters,
    sim_params::UnifiedSimulationParameters,
    backend::CoolingBackend,
)
    # Coupling group: include only summary info about the Δ-grid (to keep names short)
    R = length(coupling_params.delta_values)
    δmin = minimum(coupling_params.delta_values)
    δmax = maximum(coupling_params.delta_values)
    dmin_str = @sprintf("%.3f", δmin)
    dmax_str = @sprintf("%.3f", δmax)

    schedule_str = multi_frequency_schedule_token(coupling_params.schedule)

    coupling_group =
        "Coupling$(coupling_params.coupling)g$(coupling_params.g)te$(coupling_params.te)steps$(coupling_params.steps)" *
        "multiR$(R)dmin$(dmin_str)dmax$(dmax_str)sched$(schedule_str)"

    if coupling_params.randomize_times
        coupling_group *= "randt"
    end

    return "Cooling_$(_filename_ham_group(ham_params))_$(coupling_group)_$(_filename_sim_group(sim_params, backend))"
end

function create_filename(ham_params::HamiltonianParameters, coupling_params::CouplingParameters, sim_params::UnifiedSimulationParameters, backend::CoolingBackend)
    # Coupling group: CouplingXXg0.1te10.0steps100 (no underscores within group)
    coupling_group = "Coupling$(coupling_params.coupling)g$(coupling_params.g)te$(coupling_params.te)steps$(coupling_params.steps)"

    # Add delta if specified
    if !isnothing(coupling_params.delta)
        delta_str = @sprintf("%.3f", coupling_params.delta)
        coupling_group *= "delta$(delta_str)"
    end

    return "Cooling_$(_filename_ham_group(ham_params))_$(coupling_group)_$(_filename_sim_group(sim_params, backend))"
end
