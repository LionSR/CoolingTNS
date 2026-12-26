# Our data for the figures of Lloyd et al. and Lin Lin et al., with the axes of the originals.
#
#   julia --project=scripts/plotting scripts/plotting/plot_reproduction.jl out.png      # reads Results/reproduction

include("common.jl")

const FOLDER = "Results/reproduction"
"""Curves of a file as `name => (x, y)`, in the order of the file."""
function curves(name)
    file = joinpath(FOLDER, "$name.csv")
    isfile(file) || return []
    rows = [split(line, ",") for line in Iterators.drop(eachline(file), 1)]
    of(c) = filter(row -> row[1] == c, rows)
    return [c => (parse.(Float64, getindex.(of(c), 2)), parse.(Float64, getindex.(of(c), 3))) for c in unique(first.(rows))]
end
colour(name) = occursin("SCP", name) ? "orange" : "green"

function panel(ax, title, xlabel, ylabel; yscale="linear", xscale="linear", xlim=nothing, ylim=nothing)
    ax.set(; title, xlabel, ylabel, yscale, xscale)
    xlim === nothing || ax.set_xlim(xlim...)
    ylim === nothing || ax.set_ylim(ylim...)
end

function main(out)
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(3, 5; figsize=(18.5, 10.5), layout="constrained")
    ax(i, j) = axes[i-1, j-1]
    for (j, phase) in enumerate(("PM", "AFM"))
        for (name, (x, y)) in curves("edge")
            startswith(name, "$phase ") && ax(1, j).plot(x, y; label=last(split(name)), color=colour(name))
        end
        panel(ax(1, j), "2404.12175 Fig. 2: edge, $phase", raw"$t = \nu\theta^2$", raw"$n(t)$"; yscale="log", xlim=(0, 300), ylim=(1e-5, 1))
        ax(1, j).legend()
        for file in readdir(FOLDER)
            startswith(file, "bulk_$phase") || continue
            name, (x, y) = only(curves(first(splitext(file))))
            ax(2, j).plot(x, y; label=join(split(name)[2:end], " "), color=colour(name), ls=occursin("D32", name) ? "--" : "-", lw=occursin("0.05", name) ? 0.8 : 1.5)
        end
        panel(ax(2, j), "2404.12175 Fig. 3: bulk, $phase", raw"$t = \nu\theta^2$", raw"$n(t)$"; yscale="log",
              xlim=(0, phase == "PM" ? 3 : 10), ylim=(phase == "PM" ? 7e-5 : 3e-3, 1))
        ax(2, j).legend()
    end
    for (name, (x, y)) in curves("edge_fidelity")
        ax(1, 3).plot(x, y; label=name, color=startswith(name, "PM") ? "red" : "blue", ls=endswith(name, "SCP") ? "--" : "-")
    end
    panel(ax(1, 3), "2404.12175 Fig. 2c", raw"$\beta\Delta/\pi$", raw"$-\log\mathcal{F}/N_S$"; yscale="log")
    ax(1, 3).legend()

    for (name, (x, y)) in curves("single_spin")
        part, kind, value = split(name)
        style = part == "a" ? (color=Dict("0.3" => "red", "1.0" => "blue", "2.0" => "green")[value], ls=kind == "pop" ? ":" : "--",
                               label="$kind, " * raw"$\beta$" * " = $value") :
                              (color=kind == "pop" ? (value == "0.0" ? "blue" : "purple") : (value == "0.0" ? "red" : "orange"), ls="-",
                               label=kind * (value == "0.0" ? "" : " (rand.)"))
        ax(part == "a" ? 1 : 2, part == "a" ? 4 : 3).plot(x, y; style...)
    end
    panel(ax(1, 4), "2506.21318 Fig. 2a: one spin", raw"$\theta^2$", raw"$|\zeta_{ab}|$")
    panel(ax(2, 3), "2506.21318 Fig. 2b", raw"$T\,[\pi/g]$", raw"$|\zeta_{ab}|$"; ylim=(0, 0.0035))
    ax(1, 4).legend(), ax(2, 3).legend()

    data = curves("single_ancilla_4")
    for (name, (x, y)) in data
        kind = first(split(name))
        kind in ("E", "p0", "p0_H") || continue
        value = last(split(name))
        value == "exact" && kind == "p0_H" && continue
        column = Dict("E" => ax(2, 4), "p0" => ax(3, 1), "p0_H" => ax(3, 2))[kind]
        column.plot(x, y; label=value == "exact" ? "Lindblad" : raw"$\tau$ = " * value, color=Dict("exact" => "green", "0.1" => "blue", "1.0" => "red")[value],
                    ls=value == "exact" ? "-" : "--")
    end
    foreach(((name, (_, y)),) -> name == "E_GS" && ax(2, 4).axhline(y[1]; color="tab:blue", lw=0.8), data)
    panel(ax(2, 4), "2308.15676 Fig. 4: TFIM-4", "time", raw"$\langle E\rangle$")
    panel(ax(3, 1), "2308.15676 Fig. 4", "time", raw"$p_0$")
    panel(ax(3, 2), "2308.15676 Fig. 4", raw"evolution time with $H$", raw"$p_0$"; xscale="log", xlim=(7, 1e4))
    foreach(a -> a.legend(), (ax(2, 4), ax(3, 1), ax(3, 2)))

    for ((name, (x, y)), c) in zip(curves("boundary"), ("blue", "orange", "green", "red"))
        ax(3, 3).plot(x, y; label="N = $name", color=c)
    end
    panel(ax(3, 3), "2503.15827 Fig. 2a: boundary", raw"Lindblad time $t$", raw"$(E(t)-E_0)/N$"; yscale="log", ylim=(1e-3, 1), xlim=(0, 2500))
    ax(3, 3).legend()
    for (_, (x, y)) in curves("boundary_gap")
        ax(3, 4).plot(x, y; color="blue", marker="o", ms=3)
        ax(3, 4).plot(x, y[end] .* (x ./ x[end]) .^ 3; color="gray", ls="--", lw=0.8, label=raw"$\propto N^3$")
    end
    panel(ax(3, 4), "2503.15827 Fig. 2b", raw"$N$", raw"$\Delta_{\mathcal{L}}^{-1}$"; yscale="log", xscale="log")
    ax(3, 4).legend()

    # Overlap with the ground state under dissipation in the bulk, largest D of every N
    half(x, y) = (i = findfirst(>=(0.5), y); x[i-1] + (x[i] - x[i-1]) * (0.5 - y[i-1]) / (y[i] - y[i-1]))
    τ_mix = map(zip((6, 10, 20, 30), ("blue", "orange", "green", "red"))) do (N, c)
        _, (x, y) = only(curves("mixing_$(N)_D48_0.05"))
        ax(1, 5).plot(x, y; label="N = $N", color=c)
        half(x, y)
    end
    ax(1, 5).axhline(0.5; color="gray", lw=0.8, ls="--")
    panel(ax(1, 5), "2503.15827 Fig. 5: bulk, D = 48", raw"Lindblad time $t$", raw"$\langle\psi_0|\rho|\psi_0\rangle$")
    ax(1, 5).legend()
    ax(2, 5).plot([6, 10, 20, 30], τ_mix; color="blue", marker="o", ms=4, label="this work")
    ax(2, 5).plot([6, 10, 20, 30], [0.72, 0.97, 1.31, 1.51]; color="red", marker="x", ls="", label="read off the paper")
    panel(ax(2, 5), "2503.15827 Fig. 6", raw"$N$", raw"Lindblad time to overlap $1/2$"; xscale="log")
    ax(2, 5).legend()

    ax(3, 5).axis("off")
    fig.savefig(out; dpi=130)
end
main(ARGS...)
