"""
General plotting functions for cooling results visualization.

Standalone plotting script. Usage:
    julia --project=. scripts/plotting/plotting.jl
or:
    include("scripts/plotting/plotting.jl")
"""

# Allow tests and notebooks to include several standalone plot scripts in one session.
if !isdefined(@__MODULE__, :get_pyplot)
    Base.include(@__MODULE__, joinpath(@__DIR__, "PlotUtils.jl"))
end

using HDF5
using LaTeXStrings

# Import CoolingTNS types and functions needed by this file
using CoolingTNS:
    parse_hamiltonian_name, mean_last_window, RESULT_ENERGY, RESULT_GROUND_STATE_OVERLAP,
    RESULT_MOMENTUM_DISTRIBUTION, RESULT_K_VALUES, RESULT_MOMENTUM_GF,
    RESULT_MODE_GF, RESULT_MODE_K_INDICES, RESULT_MODE_ENERGIES,
    HDF5_PARSED_ARGS_GROUP, bath_detuning_energy,
    nearest_bath_detuning_indices, compute_energy_dispersion

if !isdefined(@__MODULE__, :_COOLINGTNS_PLOTTING_INCLUDED)
const _COOLINGTNS_PLOTTING_INCLUDED = true

function _metadata_value(file, key::AbstractString)
    if key == "ham_name"
        return key in keys(file) ? _maybe_scalar(read(file, key)) : missing
    end

    if HDF5_PARSED_ARGS_GROUP in keys(file)
        group = file[HDF5_PARSED_ARGS_GROUP]
        try
            if key in keys(group)
                return _maybe_scalar(read(group, key))
            end
        finally
            close(group)
        end
    end

    if key in keys(file)
        object = file[key]
        try
            object isa HDF5.Group && return missing
            return _maybe_scalar(read(object))
        finally
            close(object)
        end
    end

    return missing
end

function plot_energy_and_overlap(E_list, GS_overlap_list, e0, N, filename; moving_average=false, output_dir="Results")
    plt = get_pyplot()

    steps = length(E_list) - 1

    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    ax = axs[0]
    ax.plot(1:steps+1, E_list / N, alpha=0.75, marker="o", label="Cooling")
    if moving_average
        window_size = 10
        E_ma = [CoolingTNS.mean_last_window(E_list[1:i], window_size) for i in 1:length(E_list)]
        ax.plot(1:steps+1, E_ma / N, alpha=0.75, marker="o", label="Cooling (MA=$(window_size))")
    end
    ax.set_xlabel("Steps")
    ax.set_ylabel(L"Energy density $E/N$")
    ax.axhline(y=e0 / N, xmin=0, xmax=1, linewidth=1.5, color="black", label=L"$E_0/N$")
    ax.legend()

    ax = axs[1]
    ax.plot(1:steps+1, GS_overlap_list, marker="o", alpha=0.75, color="grey", label="Cooling")
    if moving_average
        GS_ma = [CoolingTNS.mean_last_window(GS_overlap_list[1:i], window_size) for i in 1:length(GS_overlap_list)]
        ax.plot(1:steps+1, GS_ma, marker="o", alpha=0.75, color="black", label="Cooling (MA=$(window_size))")
    end
    ax.set_xlabel("Steps")
    ax.set_ylabel("Ground state overlap")
    ax.legend()

    mkpath(output_dir)
    fig.savefig(joinpath(output_dir, "$(filename).pdf"), dpi=300)
end

function _stored_mode_k_indices_match_k_values(data::AbstractDict, k_values)
    haskey(data, RESULT_MODE_K_INDICES) || return nothing

    mode_k_indices = vec(Float64.(data[RESULT_MODE_K_INDICES]))
    length(mode_k_indices) == length(k_values) || return false

    N = length(k_values)
    mode_k_values = 2pi .* mode_k_indices ./ N
    return isapprox(mode_k_values, Float64.(k_values); rtol=1e-12, atol=1e-12)
end

function _stored_mode_gF_matches_momentum_gF(data::AbstractDict)
    (haskey(data, RESULT_MOMENTUM_GF) && haskey(data, RESULT_MODE_GF)) || return nothing

    momentum_gF = _maybe_scalar(data[RESULT_MOMENTUM_GF])
    mode_gF = _maybe_scalar(data[RESULT_MODE_GF])
    (momentum_gF isa Real && mode_gF isa Real) || return false
    return Int(round(momentum_gF)) == Int(round(mode_gF))
end

function _stored_mode_grid_matches_k_values(data::AbstractDict, k_values)
    k_index_match = _stored_mode_k_indices_match_k_values(data, k_values)
    k_index_match !== nothing && return k_index_match

    gF_match = _stored_mode_gF_matches_momentum_gF(data)
    gF_match !== nothing && return gF_match

    return false
end

function _stored_positive_gaps_for_k_grid(data::AbstractDict, k_values, filename)
    haskey(data, RESULT_MODE_ENERGIES) || return nothing

    εk_values = vec(Float64.(data[RESULT_MODE_ENERGIES]))
    if length(εk_values) != length(k_values)
        @warn "$(RESULT_MODE_ENERGIES) in $filename has length $(length(εk_values)), " *
              "but $(RESULT_K_VALUES) has length $(length(k_values)); ignoring stored positive gaps."
        return nothing
    end

    if !_stored_mode_grid_matches_k_values(data, k_values)
        @warn "$(RESULT_MODE_ENERGIES) in $filename is not on the plotted k-grid; " *
              "ignoring stored positive gaps."
        return nothing
    end

    return εk_values
end

function _ising_Jh_from_metadata(filename::AbstractString)
    isfile(filename) || return nothing

    try
        return h5open(filename, "r") do file
            ham_name = _metadata_value(file, "ham_name")
            if ham_name !== missing
                ham_name_str = string(ham_name)
                startswith(ham_name_str, "Ising") || return nothing

                ham_params = parse_hamiltonian_name(ham_name_str)
                return (Float64(ham_params.params.J), Float64(ham_params.params.h))
            end

            problem = _metadata_value(file, "problem")
            if problem !== missing && lowercase(string(problem)) != "ising"
                return nothing
            end

            J = _metadata_value(file, "J")
            h = _metadata_value(file, "h")
            (J === missing || h === missing) && return nothing
            return (Float64(J), Float64(h))
        end
    catch e
        @warn "Could not derive Ising dispersion metadata from $filename" exception=(e, catch_backtrace())
        return nothing
    end
end

function _positive_gaps_for_momentum_plot(data::AbstractDict, filename::AbstractString, k_values)
    εk_values = _stored_positive_gaps_for_k_grid(data, k_values, filename)
    εk_values !== nothing && return εk_values

    ising_params = _ising_Jh_from_metadata(filename)
    ising_params === nothing && return nothing

    J, h = ising_params
    return compute_energy_dispersion(k_values, J, h)
end

function _add_momentum_detuning_markers!(ax, k_values, εk_values, delta)
    εk_values === nothing && return Int[]

    δ_abs = bath_detuning_energy(delta)
    δ_abs === nothing && return Int[]

    detuning_indices = nearest_bath_detuning_indices(εk_values, delta)
    isempty(detuning_indices) && return detuning_indices

    line_label = "nearest |Δ| = $(_detuning_label_value(δ_abs))"
    for (i, idx) in enumerate(detuning_indices)
        label = i == 1 ? line_label : "_nolegend_"
        ax.axvline(x=k_values[idx], color="red", linestyle="--",
                   linewidth=1.5, alpha=0.55, label=label)
    end

    return detuning_indices
end

"""
    plot_momentum_distribution(filename; steps_to_plot=nothing, save_fig=true, show_fig=false)

Plot the raw Fourier momentum distribution ``\\tilde n_k`` vs k at a subset of
cooling steps.

If the file contains a scalar `delta`, the plot marks the momentum values whose
positive quasiparticle gaps are closest to `|delta|`. The gap values are read
from `RESULT_MODE_ENERGIES` when they match `RESULT_K_VALUES`; otherwise, for
Ising data with `J` and `h` metadata, they are reconstructed from the canonical
dispersion helper. No marker is drawn when no gap convention is available.
"""
function plot_momentum_distribution(filename; steps_to_plot=nothing, save_fig=true, show_fig=false)
    plt = get_pyplot()

    data = read_h5_data(filename)
    data === nothing && return

    if !haskey(data, RESULT_MOMENTUM_DISTRIBUTION) || !haskey(data, RESULT_K_VALUES)
        @warn "No k-space data found in file $filename"
        return
    end

    momentum_dist = data[RESULT_MOMENTUM_DISTRIBUTION]
    k_values = data[RESULT_K_VALUES]
    total_steps = size(momentum_dist, 1)
    step_indices = select_evolution_steps(total_steps; steps_to_plot=steps_to_plot)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = get_evolution_colors(plt, length(step_indices))

    for (i, step) in enumerate(step_indices)
        if step <= total_steps
            n_k = momentum_dist[step, :]
            label = step == 1 ? "Initial" : "Step $step"
            ax.plot(k_values, n_k, "o-", color=colors[i], label=label, markersize=4)
        end
    end

    εk_values = _positive_gaps_for_momentum_plot(data, filename, k_values)
    _add_momentum_detuning_markers!(ax, k_values, εk_values, get(data, "delta", nothing))

    ax.set_xlabel(L"Momentum $k$")
    ax.set_ylabel(RAW_FOURIER_OCCUPATION_LABEL)
    ax.set_title("Raw Fourier Occupation Evolution")
    ax.legend()
    ax.grid(true, alpha=0.3)
    plt.tight_layout()

    if save_fig
        base_name = extract_filename_base(filename)
        save_figure(fig, dirname(filename), "momentum_dist_$(base_name).pdf")
    end

    _maybe_show_figure(plt, show_fig)
    return fig
end

"""
    plot_momentum_distribution_heatmap(filename; save_fig=true, show_fig=false)

Plot the raw Fourier momentum distribution as a heatmap showing ``\\tilde n_k``
vs (k, step).
"""
function plot_momentum_distribution_heatmap(filename; save_fig=true, show_fig=false)
    plt = get_pyplot()

    data = read_h5_data(filename)
    data === nothing && return

    if !haskey(data, RESULT_MOMENTUM_DISTRIBUTION) || !haskey(data, RESULT_K_VALUES)
        @warn "No k-space data found in file $filename"
        return
    end

    momentum_dist = data[RESULT_MOMENTUM_DISTRIBUTION]
    k_values = data[RESULT_K_VALUES]
    total_steps = size(momentum_dist, 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    im = ax.imshow(
        transpose(momentum_dist),
        aspect="auto",
        origin="lower",
        extent=[1, total_steps, k_values[1], k_values[end]],
        cmap="hot",
        interpolation="nearest",
    )

    ax.set_xlabel("Cooling Step")
    ax.set_ylabel(L"Momentum $k$")
    ax.set_title("Raw Fourier Occupation Evolution Heatmap")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(RAW_FOURIER_OCCUPATION_LABEL)

    if 0 in k_values
        ax.axhline(y=0, color="white", linestyle="--", alpha=0.5, linewidth=1)
    end

    plt.tight_layout()

    if save_fig
        base_name = extract_filename_base(filename)
        save_figure(fig, dirname(filename), "momentum_dist_heatmap_$(base_name).pdf")
    end

    _maybe_show_figure(plt, show_fig)
    return fig
end

"""
    plot_data(filename; moving_average=false, output_dir=nothing)

Convenience wrapper: load the energy and ground-state-overlap result keys,
`e₀`, and `N` from an HDF5 results file and generate the standard
energy/overlap plot.

The plot is saved next to the HDF5 file (same directory) unless `output_dir` is
provided.
"""
function plot_data(filename::AbstractString; moving_average::Bool=false, output_dir=nothing)
    data = read_h5_data(filename)
    data === nothing && return nothing

    for key in ("e₀", RESULT_ENERGY, RESULT_GROUND_STATE_OVERLAP, "N")
        if !haskey(data, key)
            @warn "Missing key \"$key\" in file $filename"
            return nothing
        end
    end

    e0 = _maybe_scalar(data["e₀"])
    E_list = data[RESULT_ENERGY]
    GS_overlap_list = data[RESULT_GROUND_STATE_OVERLAP]
    N = Int(_maybe_scalar(data["N"]))

    out_dir = output_dir === nothing ? dirname(filename) : output_dir
    base = extract_filename_base(filename)

    plot_energy_and_overlap(E_list, GS_overlap_list, e0, N, base; moving_average=moving_average, output_dir=out_dir)

    return nothing
end

end
