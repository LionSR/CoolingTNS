# Effect of depolarizing noise on the steady state, after the noise figures of arXiv:2503.24330.
#
#   julia --project=scripts/plotting scripts/plotting/plot_noise.jl out.pdf Results/noise/*_modes.csv
#
# Averages over the second half of the cycles. Left: e against κ/g² for every N, R and Dmax among the files. Middle
# and right: E_k and e_k for every κ, at the largest N of the files with R = 11 and the smallest Dmax.

include("common.jl")

const COLORS = [(0.93, 0.69, 0.13), (0.20, 0.60, 0.86), (0.47, 0.67, 0.19), (0.84, 0.24, 0.31), (0.46, 0.44, 0.70)]
const GRAY = (0.5, 0.5, 0.5)

function read_run(file)
    (; n, ϵ, e, error) = read_modes(file)
    kept = late(n)
    R = length(bath_frequencies(file))
    return (; N=length(ϵ), R, D=Int(parameter(file, "maxdim")), noise=parameter(file, "κ") / parameter(file, "g")^2,
            k=quasimomenta(ϵ, file) ./ π, ϵ, e_k=vec(mean(e[:, kept]; dims=2)), error=vec(mean(error[:, kept]; dims=2)),
            late_mean(replace(file, "_modes.csv" => ".csv"))...)
end

function main(out, files...)
    plt.rcParams.update(STYLE)
    runs = sort(read_run.(files); by=r -> r.noise)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), layout="constrained")
    series = sort(unique((r.N, r.R, r.D) for r in runs))
    for (i, key) in enumerate(series)
        chosen = filter(r -> (r.N, r.R, r.D) == key, runs)
        N, R, D = key
        axes[0].errorbar(getfield.(chosen, :noise), getfield.(chosen, :e), yerr=getfield.(chosen, :e_error), marker="osv^D"[i], mfc="none",
                         ms=4, lw=1, color=COLORS[i], label="\$N=$N,\\ R=$R,\\ D=$D\$")
    end
    axes[0].set(xlabel="\$\\kappa/g^2\$", ylabel="\$e\$", xscale="symlog", yscale="log", xlim=(-0.004, 1.5))
    axes[0].set_xscale("symlog", linthresh=0.03)
    axes[0].legend(loc="upper left", fontsize=7)
    N = maximum(r.N for r in runs)
    D = minimum(r.D for r in runs if r.N == N && r.R == 11)
    spectra = filter(r -> (r.N, r.R, r.D) == (N, 11, D), runs)
    for (color, r) in zip(COLORS, spectra)
        label = "\$\\kappa/g^2=$(round(r.noise; digits=2))\$"
        for (ax, scale, offset) in ((axes[1], r.ϵ ./ 2, 1), (axes[2], 1, 0))
            y, δ = scale .* (r.e_k .- offset), scale .* r.error
            ax.plot(r.k, y, marker="o", mfc="none", ms=3, mew=0.7, lw=1, color=color, label=label)
            ax.fill_between(r.k, y .- δ, y .+ δ, color=color, alpha=0.2, lw=0)
        end
    end
    axes[1].plot(first(spectra).k, -first(spectra).ϵ ./ 2, color=GRAY, lw=1, label="GS")
    axes[1].set(xlabel="\$k/\\pi\$", ylabel="\$E_k\$", xlim=(0, 1), title="\$N=$N,\\ R=11\$")
    axes[2].set(xlabel="\$k/\\pi\$", ylabel="\$e_k\$", xlim=(0, 1), yscale="log", title="\$N=$N,\\ R=11\$")
    axes[1].legend(loc="lower left", fontsize=7)
    fig.savefig(out, dpi=200)
end

main(ARGS...)
