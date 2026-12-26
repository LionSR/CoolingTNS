# Mode energies after different numbers of cycles, in the layout of Fig. 3 of arXiv:2503.24330, from
# the *_modes.csv files of scripts/run.jl.
#
#   julia --project=scripts/plotting scripts/plotting/plot_modes.jl out.pdf Results/small/*_modes.csv
#
# One row per file. Left: E_k = ϵ_k (e_k - 1)/2, which sums to E and is -ϵ_k/2 in the ground state.
# Right: relative energy e_k, which is 2 in the highest state, 1 at infinite temperature
# and 0 in the ground state. Lines are means over the runs, bands their standard error.

include("common.jl")

const YELLOW, GRAY = (0.93, 0.69, 0.13), (0.5, 0.5, 0.5)
# cycles => color and symbol; the initial state and the ground state are drawn as in the paper
const CYCLES = [10 => ((0.84, 0.24, 0.31), "s"), 30 => ((0.85, 0.33, 0.10), "v"), 60 => ((0.20, 0.60, 0.86), "D"),
                100 => ((0.47, 0.67, 0.19), "o"), 250 => ((0.46, 0.44, 0.70), "^")]

function draw(file, left, right)
    (; n, ϵ, e, error) = read_modes(file)
    N = length(ϵ)
    k = quasimomenta(ϵ, file) ./ π
    function curve(ax, scale, offset, cycle, color, marker, label)
        c = findfirst(==(cycle), n)
        y, δ = scale .* (e[:, c] .- offset), scale .* error[:, c]
        ax.plot(k, y, marker=marker, mfc="none", color=color, ms=3, mew=0.7, lw=1, label=label)
        ax.fill_between(k, y .- δ, y .+ δ, color=color, alpha=0.2, lw=0)
    end
    left.plot(k, -ϵ ./ 2, color=GRAY, lw=1)
    left.text(k[1], -ϵ[1] / 2 - 0.12ϵ[N], "GS", color=GRAY, ha="center", va="top")
    for (cycle, (color, marker)) in [0 => (YELLOW, "o"); filter(c -> first(c) in n, CYCLES)]
        label = cycle == 0 ? "Initial" : "\$n=$cycle\$"
        curve(left, ϵ ./ 2, 1, cycle, color, marker, label)
        curve(right, 1, 0, cycle, color, marker, label)
    end
    left.set(xlabel="\$k/\\pi\$", ylabel="\$E_k\$", xlim=(0, 1), title="\$N=$N\$")
    right.set(xlabel="\$k/\\pi\$", ylabel="\$e_k\$", xlim=(0, 1), ylim=(3e-3, 3), yscale="log", title="\$N=$N\$")
    right.legend(loc="lower right", bbox_to_anchor=(1.32, 0.25))
end

function main(out, files...)
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(length(files), 2, figsize=(7.8, 2.7length(files)), squeeze=false, layout="constrained")
    foreach(((i, file),) -> draw(file, axes[i-1, 0], axes[i-1, 1]), enumerate(files))
    fig.savefig(out, dpi=200)
end

main(ARGS...)
