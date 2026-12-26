# The figures of the Gaussian calculations (arXiv:2503.24330 and arXiv:2606.20551) for the spin chain.
#
#   julia --project=scripts/plotting scripts/plotting/plot_free_chain.jl out.pdf Results
#
# and the three most important ones as out_summary.pdf, for a report. It reads the results of experiments/spectra.jl,
# angles.jl, frequencies.jl, size.jl and optimum.jl, with ZZ coupling except for the YY runs of angles.jl. The summary reads
# experiments/exchange_chain.jl, the runs with the exchange coupling. Points are averages over
# the second half of the cycles. Dashed lines are the weak-coupling rates of free fermions, for comparison only: the spin
# coupling carries a Jordan-Wigner string, and depolarizing noise on spins is not Gaussian.

include("common.jl")

const COLORS = [(0.85, 0.33, 0.10), (0.22, 0.49, 0.72), (0.40, 0.65, 0.15), (0.49, 0.18, 0.56), (0.93, 0.69, 0.13)]
const GRAY = (0.5, 0.5, 0.5)

function read_run(file)
    (; n, ϵ, e, error) = read_modes(replace(file, ".csv" => "_modes.csv"))
    Δ = bath_frequencies(file)
    value(name) = parameter(file, name)
    return (; N=length(ϵ), g=value("g"), t=value("t"), κ=value("κ"), D=Int(value("maxdim")), θ=atan(value("h"), value("J")), Δ,
            V_SB=match(r"Coupling\(\[?\(?[\d., ]*\"(\w)", header(file))[1], initial=match(r"initial=:(\w+)", header(file))[1], n, ϵ, e_k=e, error, k=quasimomenta(ϵ, file) ./ π,
            random_times=occursin("random_times=true", header(file)), late_mean(file)...)
end
"""The noiseless runs of a folder, and the noisy ones with the converged state: density operators for ZZ, trajectories for the exchange coupling."""
function read_folder(folder; noisy="DensityOperator")
    files = result_files(folder)
    return read_run.(filter(f -> parameter(f, "κ") == 0 || occursin(noisy, header(f)), files))
end

"""Cooling and heating per cycle of a fermion mode at weak coupling, Eq. 56 of arXiv:2606.20551, and its noise."""
function rates(ϵ, r)
    lorentzian(δ) = 2r.g^2 / (δ^2 + 1.5 / r.t^2)
    return mean(lorentzian.(r.Δ .- ϵ)), mean(lorentzian.(r.Δ .+ ϵ)), r.κ * r.t
end
function fermion_e(ϵ, r)
    cooling, heating, noise = rates(ϵ, r)
    return 2(heating + noise) / (cooling + heating + 2noise)
end
fermion_total(r) = sum(ϵ -> ϵ * fermion_e(ϵ, r), r.ϵ) / sum(r.ϵ)

"""Rate per cycle of every mode, from the cycles between 80 % and 20 % of the way to its late average."""
function decay_rates(r)
    return map(axes(r.e_k, 1)) do k
        e = r.e_k[k, :]
        final = mean(e[late(r.n)])
        remaining = (e .- final) ./ (e[1] - final)
        first_below(x) = (i = findfirst(<(x), remaining); i == 1 ? 0.0 : r.n[i-1] + (r.n[i] - r.n[i-1]) * (remaining[i-1] - x) / (remaining[i-1] - remaining[i]))
        log(4) / (first_below(0.2) - first_below(0.8))
    end
end

late_modes(r) = vec(mean(r.e_k[:, late(r.n)]; dims=2))
"""Mean number of excitations per mode, `e_k / 2`."""
excitations(r) = mean(late_modes(r)) / 2
points(ax, x, runs; color, marker="o", label="", y=r -> r.e) =
    ax.errorbar(x, y.(runs), yerr=getfield.(runs, :e_error), marker=marker, mfc="none", ms=4, lw=1, color=color, label=label)
power(x) = "10^{$(round(Int, log10(x)))}"

function steady_modes(ax, r; color, label="")
    ax.plot(r.k, late_modes(r), marker="o", mfc="none", ms=3, lw=1, color=color, label=label)
    ax.plot(r.k, fermion_e.(r.ϵ, Ref(r)), "--", lw=0.9, color=color)
    ax.set(xlabel="\$k/\\pi\$", ylabel="\$e_k\$", xlim=(0, 1))
end
function mode_rates(ax, r; color)
    ax.plot(r.k, decay_rates(r) ./ r.g^2, marker="o", mfc="none", ms=3, lw=1, color=color)
    ax.plot(r.k, [sum(rates(ϵ, r)[1:2]) for ϵ in r.ϵ] ./ r.g^2, "--", lw=0.9, color=color)
    ax.set(xlabel="\$k/\\pi\$", ylabel="\$\\alpha_k/g^2\$", xlim=(0, 1), yscale="log")
end

function single_time(ax, r)
    ax.plot(r.k, r.ϵ ./ 2 .* (r.e_k[:, 1] .- 1), color=COLORS[5], lw=1, label="\$n=0\$")
    for (color, n) in zip(COLORS, (10, 100, 1000))
        ax.plot(r.k, r.ϵ ./ 2 .* (r.e_k[:, findfirst(==(n), r.n)] .- 1), marker="o", mfc="none", ms=3, lw=1, color=color, label="\$n=$n\$")
    end
    ax.plot(r.k, -r.ϵ ./ 2, color=GRAY, lw=1, label="GS")
    ax.set(xlabel="\$k/\\pi\$", ylabel="\$E_k\$", xlim=(0, 1))
    ax.legend(fontsize=6)
end

"""Cooling of the modes from a hot start, the steady state against `N`, and the best `t` for a given noise."""
function summary_figure(out, runs_exchange)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.4), layout="constrained")
    # noiseless sizes at D = 16 from a cold start, the other starts and D are checks of the truncation
    sizes = filter(r -> r.D == 16 && r.initial == "cold" && (r.κ == 0 || r.κ ≈ 0.1r.g^2), runs_exchange)
    optimum = filter(r -> r.N == 20 && r.κ > 0 && !(r.κ ≈ 0.1 * 0.05^2) && r.initial == "cold", runs_exchange)
    hot = filter(r -> r.initial == "hot" && r.t == 10 && r.κ == 0, runs_exchange)
    r = argmax(r -> (r.N, r.D), hot)
    shown = [1; [argmin(abs.(r.n .- n)) for n in (10, 20, 50, 400)]]
    for (i, j) in enumerate(shown)
        axes[0].plot(r.k, r.ϵ ./ 2 .* (r.e_k[:, j] .- 1), "o-", ms=2.5, lw=0.9, color=plt.cm.plasma(0.85 - 0.2(i - 1)), label="\$n=$(Int(r.n[j]))\$")
    end
    axes[0].plot(r.k, -r.ϵ ./ 2, "k--", lw=0.9, label="ground state")
    axes[0].set(xlabel="\$k/\\pi\$", ylabel="\$E_k\$", xlim=(0, 1), ylim=(-0.75, 1.55), title="\$N=$(r.N)\$")
    for (i, (t, noisy, label)) in enumerate(((20.0, false, "\$t=20\$"), (10.0, false, "\$t=10\$"), (10.0, true, "\$t=10,\\ \\kappa=0.1g^2\$")))
        runs = sort(filter(r -> r.t == t && (r.κ > 0) == noisy, sizes); by=r -> r.N)
        axes[1].errorbar(getfield.(runs, :N), getfield.(runs, :e), getfield.(runs, :e_error), fmt="o-", ms=3.5, lw=1, capsize=2, color=COLORS[i], label=label)
    end
    check = sort(filter(r -> r.D == 32 && r.initial == "cold" && r.t == 10 && r.κ ≈ 0.1r.g^2, runs_exchange); by=r -> r.N)
    axes[1].errorbar(getfield.(check, :N), getfield.(check, :e), getfield.(check, :e_error), fmt="s", ms=5, mfc="none", capsize=2, color=COLORS[3], label="same, \$D=32\$")
    axes[1].set(xlabel="\$N\$", ylabel="steady state \$e\$", yscale="log", xscale="log", ylim=(1e-4, 20))
    for (i, κ) in enumerate((1e-5, 1e-4, 1e-3))
        runs = sort(filter(r -> r.g * r.t ≈ 0.5 && r.κ == κ, optimum); by=r -> r.t)
        axes[2].errorbar(getfield.(runs, :t), getfield.(runs, :e), getfield.(runs, :e_error), fmt="o-", ms=3.5, lw=1, capsize=2, color=COLORS[i], label="\$\\kappa=$(power(κ))\$")
    end
    axes[2].set(xlabel="mean time of a cycle \$t\$", ylabel="steady state \$e\$", xscale="log", yscale="log", ylim=(0.002, 2))
    log_ticks(axes[1], "x", [10, 20, 40, 100], ["10", "20", "40", "100"])
    log_ticks(axes[2], "x", [1.25, 2.5, 5, 10, 20], ["1.25", "2.5", "5", "10", "20"])
    for (i, ax) in enumerate(axes)
        ax.legend(fontsize=6, loc="upper right", ncol=i == 2 ? 1 : 2, columnspacing=1); ax.text(0.03, 0.97, "($("abc"[i]))", transform=ax.transAxes, va="top", fontsize=9)
    end
    base, extension = splitext(out)
    fig.savefig("$(base)_summary$extension", dpi=400)
end

"""All runs with the ZZ coupling."""
function zz_figure(out, results)
    spectra, angles, frequencies, sizes, optimum = (read_folder(joinpath(results, x)) for x in ("spectra", "angles", "frequencies", "size", "optimum"))
    fig, axes = plt.subplots(4, 4, figsize=(13, 11.5), layout="constrained")
    ax(row, column) = axes[row-1, column-1]
    pick(runs; conditions...) = filter(r -> all(isequal(getfield(r, name), value) for (name, value) in conditions), runs)
    frequencies_of(r) = length(r.Δ)
    chain40 = pick(spectra; N=40)

    fixed = only(pick(chain40; random_times=false))
    single_time(ax(1, 1), fixed)
    ax(1, 1).set_title("Fig. 3: fixed \$t_m=20\$, \$g=0.01\$")
    ax(1, 2).plot(fixed.k, fixed.e_k[:, end], marker="o", mfc="none", ms=3, lw=1, color=COLORS[3])
    ax(1, 2).set(xlabel="\$k/\\pi\$", ylabel="\$e_k\$", xlim=(0, 1), title="Fig. 3: \$n=1000\$")
    one = sort(pick(chain40; g=0.025); by=r -> r.D)
    foreach((r, color) -> steady_modes(ax(1, 3), r; color, label="\$D=$(r.D)\$"), one, COLORS)
    ax(1, 3).legend()
    ax(1, 3).set_title("Fig. 4: \$R=1,\\ t=20\$")
    mode_rates(ax(1, 4), last(one); color=COLORS[2])
    ax(1, 4).set_title("Fig. 4: \$R=1,\\ t=20\$")

    several = sort(filter(r -> frequencies_of(r) > 1, chain40); by=r -> (frequencies_of(r), r.t))
    for (column, r) in enumerate(several)
        steady_modes(ax(2, column), r; color=COLORS[1])
        foreach(Δ -> ax(2, column).axvline(acos(clamp((Δ^2 - 1) / sin(2r.θ), -1, 1)) / π, color=COLORS[1], ls=":", lw=0.6), r.Δ)
        ax(2, column).set_title("Fig. $(frequencies_of(r) == 3 ? 7 : 8): \$R=$(frequencies_of(r)),\\ t=$(Int(r.t))\$")
    end
    mode_rates(ax(2, 4), several[1]; color=COLORS[2])
    ax(2, 4).set_title("Fig. 7: \$R=3,\\ t=50\$")

    for (i, (g, V_SB)) in enumerate(((0.025, "Z"), (0.025, "Y"), (0.1, "Z")))
        runs = sort(pick(angles; g, V_SB); by=r -> r.θ)
        points(ax(3, 1), getfield.(runs, :θ) ./ π, runs; color=COLORS[i], marker="os^"[i], label="\$$V_SB$V_SB,\\ g=$g\$")
        i == 1 && ax(3, 1).plot(getfield.(runs, :θ) ./ π, fermion_total.(runs), "--", color=GRAY, lw=1, label="fermions")
    end
    ax(3, 1).set(xlabel="\$\\theta/\\pi\$", ylabel="\$e\$", yscale="log", title="Figs. 5, 6: \$R=1,\\ t=20\$")
    for (i, g) in enumerate((0.01, 0.1))
        runs = sort(pick(frequencies; g, t=50.0); by=frequencies_of)
        points(ax(3, 2), frequencies_of.(runs), runs; color=COLORS[i], label="\$g=$g\$")
        i == 1 && ax(3, 2).plot(frequencies_of.(runs), fermion_total.(runs), "--", color=GRAY, lw=1, label="fermions")
    end
    ax(3, 2).set(xlabel="\$R\$", ylabel="\$e\$", yscale="log", title="Fig. 9: \$t=50\$")
    for (i, (t, noisy)) in enumerate(((10.0, false), (20.0, false), (10.0, true)))
        runs = sort(filter(r -> r.t == t && (r.κ > 0) == noisy, sizes); by=r -> r.N)
        points(ax(3, 3), getfield.(runs, :N), runs; color=COLORS[i], label="\$t=$(Int(t)),\\ \\kappa/g^2=$(noisy ? 0.1 : 0)\$")
        ax(3, 3).plot(getfield.(runs, :N), fermion_total.(runs), "--", color=COLORS[i], lw=0.9)
    end
    ax(3, 3).set(xlabel="\$N\$", ylabel="\$e\$", yscale="log", xscale="log", title="Fig. 10: random \$\\Delta_r\$, \$gt=0.5\$")
    runs = sort(pick(frequencies; g=0.025); by=frequencies_of)
    spacing = [(r.Δ[2] - r.Δ[1]) * r.t / √1.5 for r in runs]
    points(ax(3, 4), spacing, runs; color=COLORS[1], label="spins")
    ax(3, 4).plot(spacing, fermion_total.(runs), "--", color=GRAY, lw=1, label="fermions")
    ax(3, 4).set(xlabel="\$x\$ (spacing / linewidth)", ylabel="\$e\$", title="2606 Fig. 8: \$t=20,\\ \\kappa/g^2=0.1\$")

    same_gt = filter(r -> r.g * r.t ≈ 0.5, optimum)
    κs = sort(unique(getfield.(same_gt, :κ)))
    best = similar(κs)
    best_fermions = similar(κs)
    for (i, κ) in enumerate(κs)
        runs = sort(pick(same_gt; κ); by=r -> r.t)
        points(ax(4, 1), getfield.(runs, :t), runs; color=COLORS[i], label="\$\\kappa=$(power(κ))\$")
        ax(4, 1).plot(getfield.(runs, :t), fermion_total.(runs), "--", color=COLORS[i], lw=0.9)
        best[i], best_fermions[i] = minimum(getfield.(runs, :e)), minimum(fermion_total.(runs))
    end
    ax(4, 1).set(xlabel="\$t\$", ylabel="\$e\$", xscale="log", yscale="log", title="2606 Fig. 4: \$gt=0.5\$")
    ax(4, 2).plot(κs, best, "o-", mfc="none", ms=4, lw=1, color=COLORS[1], label="spins")
    ax(4, 2).plot(κs, best_fermions, "--", color=GRAY, lw=1, label="fermions")
    ax(4, 2).plot(κs, best[2] .* (κs ./ κs[2]) .^ (1 / 3), ":", color=COLORS[2], lw=1, label="\$\\propto\\kappa^{1/3}\$")
    ax(4, 2).set(xlabel="\$\\kappa\$", ylabel="\$e_{\\rm opt}\$", xscale="log", yscale="log", title="2606 Fig. 4: best \$t\$")
    for (i, g) in enumerate((0.025, 0.1))
        runs = sort(pick(filter(r -> !(r.g * r.t ≈ 0.5), optimum); g, t=10.0); by=r -> r.κ)
        x = getfield.(runs, :κ) ./ g^2
        points(ax(4, 3), x, runs; color=COLORS[i], label="\$e,\\ g=$g\$")
        ax(4, 3).plot(x, excitations.(runs), marker="s", mfc="none", ms=4, lw=1, ls="-.", color=COLORS[i], label="excitations, \$g=$g\$")
        i == 1 && ax(4, 3).plot(x, fermion_total.(runs), "--", color=GRAY, lw=1, label="fermions")
    end
    ax(4, 3).set(xlabel="\$\\kappa/g^2\$", ylabel="\$e\$, excitations per mode", xlim=(0, 3.2), ylim=(0, nothing), title="2606 Fig. 9: \$t=10\$")
    for (color, κ) in zip(COLORS, (0.0, 3e-5, 1e-4)), (R, style) in ((1, ":"), (11, "-"))
        for r in filter(r -> r.N == 20 && r.κ == κ && frequencies_of(r) == R, spectra)
            ax(4, 4).plot(r.k, r.ϵ ./ 2 .* (late_modes(r) .- 1), style, marker="o", mfc="none", ms=3, lw=1, color=color, label="\$\\kappa=$(κ),\\ R=$R\$")
        end
    end
    ax(4, 4).set(xlabel="\$k/\\pi\$", ylabel="\$E_k\$", xlim=(0, 1), title="Fig. 12: \$g=0.01,\\ t=50\$")
    foreach(a -> a.legend(fontsize=6), (ax(3, 1), ax(3, 2), ax(3, 3), ax(3, 4), ax(4, 1), ax(4, 2), ax(4, 3), ax(4, 4)))
    fig.savefig(out, dpi=170)
end

function main(out, results)
    plt.rcParams.update(STYLE)
    summary_figure(out, read_folder(joinpath(results, "exchange_chain"); noisy=r"Trajectory.*seed=100"s))
    zz_figure(out, results)
end

main(ARGS...)
