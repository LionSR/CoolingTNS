# Figures of the report: random times, protocols at equal gate errors, the law of the gate errors, preparation and checks of the methods.
#
#   julia --project=scripts/plotting scripts/plotting/plot_report.jl <output directory> Results [names of figures]
include("common.jl")
using LinearAlgebra
const COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
const RC = merge(STYLE, Dict("font.size" => 8, "axes.labelsize" => 9, "axes.titlesize" => 8, "legend.fontsize" => 6.5, "axes.linewidth" => 0.8,
                             "lines.linewidth" => 1.2, "lines.markersize" => 4, "savefig.dpi" => 400, "savefig.bbox" => "tight", "pdf.fonttype" => 42))
letter(ax, x) = ax.text(0.03, 0.97, "($x)", transform=ax.transAxes, va="top", ha="left", fontsize=9)
save(fig, out, name) = foreach(ext -> fig.savefig(joinpath(out, "$name.$ext")), ("pdf", "png"))

"""Rows of a `;` separated table with a header line, as named tuples of strings and numbers."""
function rows(file)
    lines = filter(!startswith("#"), readlines(file))
    names = Tuple(Symbol.(split(lines[1], ";")))
    value(x) = something(tryparse(Float64, x), String(x))
    return [NamedTuple{names}(Tuple(value.(split(l, ";")))) for l in lines[2:end]]
end
"""Mean `e` of the last half of the cycles and its standard error over the runs of a sweep, with the parameters from the header."""
function sweep(directory)
    isdir(directory) || return NamedTuple[]
    out = map(result_files(directory)) do f
        (; e, e_error) = late_mean(f)
        text = header(f)
        number(pattern) = parse(Float64, match(pattern, text)[1])
        (; N=number(r"N=(\d+)"), θ=atan(number(r" h=([^ ]+)"), number(r" J=([^ ]+)")) / π, p_2=number(r"p_2=([^ ]+)"), D=number(r"maxdim=(\d+)"),
           g=number(r"\)\]\)?\]? g=([^ ]+)"), t=number(r" t=([^ ]+)"), f=match(r" f=(\w+)", text)[1], R=length(bath_frequencies(f)), random=occursin("random_times=true", text),
           rewind=occursin("rewind=true", text), coupling=occursin("\"Y\", \"Y\"", text) ? "exchange" : "ZZ", e, error=e_error)
    end
    return out
end
near(a, b) = abs(a - b) < 0.002
"""Row of `PROTOCOLS` for a run of a sweep."""
kind(r) = r.f == "Constant" ? (r.R == 1 ? 3 : r.random ? 1 : 2) : r.f == "StepFilter" ? 4 : r.f == "GaussianFilter" ? (r.R == 1 ? 5 : 6) : r.rewind ? 8 : 7

"""Axis of a panel with one row per protocol and `e` on a logarithmic scale."""
function protocol_axis(ax, title)
    ax.set(xscale="log", xlim=(0.017, 0.65), xlabel="\$e\$", title="\$\\theta=$title\$"); ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(true)
    log_ticks(ax, "x", [0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"]); ax.tick_params(axis="y", which="minor", left=false, right=false)
end

"""Rate of a transition with energy `ω` off resonance, for a contact of duration `τ`."""
S(ω, τ) = iszero(ω) ? τ^2 : 4sin(ω * τ / 2)^2 / ω^2
mean_S(ω, t) = mean(S(ω, 2t * (j - 0.5) / 400) for j in 1:400)

function random_times(out, results)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6), layout="constrained")
    t, ϵ = 20.0, range(0.42, 1.35; length=300)
    rate(F, δ) = [δ * sum(F(Δ - x, t) for Δ in 0.9 .+ δ .* (-150:150)) / (2π * t) for x in ϵ]
    ax = axes[0]
    ax.plot(ϵ, [S(0.9 - x, t) / t^2 for x in ϵ], color="0.6", lw=0.9, label="one \$\\Delta\$, fixed \$t\$")
    ax.plot(ϵ, rate(mean_S, 2π / t), color=COLORS[2], ls="--", label="\$\\delta\\Delta=2\\pi/t\$, random \$t_m\$")
    ax.plot(ϵ, rate(S, 2π / t), color=COLORS[1], label="\$\\delta\\Delta=2\\pi/t\$, fixed \$t\$")
    ax.set(xlabel="mode energy \$\\epsilon_k\$", ylabel="cooling rate (normalized)", ylim=(0, 1.9), xlim=(0.42, 1.35))
    ax.legend(loc="upper right"); letter(ax, "a")
    ax, n20 = axes[1], [sweep(joinpath(results, "compare_n20")); sweep(joinpath(results, "random_times"))]
    for (color, file, θ, name) in ((COLORS[3], "0.1667", 1 / 6, "\\pi/6"), (COLORS[1], "0.28", 0.28, "0.28\\pi"), (COLORS[2], "0.3333", 0.3333, "\\pi/3"))
        table = filter(r -> r.coupling == "exchange", rows(joinpath(results, "compare_methods", "3_$file.csv")))
        for (protocol, random, style, fill) in (("multi_frequency, fixed t", false, "-", color), ("multi_frequency", true, "--", "white"))
            p = sort(unique(r.p_2 for r in table))
            best = [minimum(r.e for r in table if r.p_2 == x && r.protocol == protocol) for x in p]
            ax.loglog(p, best, style, marker="o", color=color, mfc=fill, label=random ? nothing : "\$\\theta=$name\$")
            points = sort(filter(r -> r.f == "Constant" && r.R > 1 && r.random == random && near(r.θ, θ) && r.D == 128 && r.coupling == "exchange", n20); by=r -> r.p_2)
            isempty(points) || ax.errorbar([r.p_2 for r in points] .* 1.12, [r.e for r in points], [r.error for r in points], fmt="D", color=color, mfc=fill, ms=4.5, capsize=2)
        end
    end
    ax.plot([], [], "-", color="k", label="fixed \$t\$"); ax.plot([], [], "--", color="k", label="random \$t_m\$")
    ax.plot([], [], "D", color="k", label="\$N=20\$")
    ax.set(xlabel="two-spin gate error \$p_2\$", ylabel="steady state \$e\$"); ax.legend(ncol=2, loc="lower right"); letter(ax, "b")
    log_ticks(ax, "x", [3e-4, 1e-3, 3e-3], ["\$3\\times10^{-4}\$", "\$10^{-3}\$", "\$3\\times10^{-3}\$"]); log_ticks(ax, "y", [0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"]); ax.set_ylim(0.02, 0.4)
    save(fig, out, "random_times")
end

const PROTOCOLS = ("multi_frequency" => "random \$\\Delta\$ and \$t_m\$ (CP)", "multi_frequency, fixed t" => "random \$\\Delta\$, fixed \$t\$", "single_frequency" => "one \$\\Delta\$, fixed \$t\$",
                   "step_filtered" => "\$\\sin/\\sinh\$ (MCP)", "gaussian_filtered" => "Gaussian (LA)", "gaussian_filtered, random Δ" => "Gaussian, random \$\\Delta\$", "band_filtered" => "erf (DCL)", "band_filtered, rewound" => "erf, rewound (DCL)")
"""`e` of the best product state with all spins at one angle to the field."""
function product_state(N, θ)
    J, h = cospi(θ) / 2, sinpi(θ) / 2
    E = sum(svdvals([i == j ? h : j == i + 1 ? J : 0.0 for i in 1:N, j in 1:N]))
    s = min(1, N * h / (2(N - 1) * J))
    return 1 - ((N - 1) * J * (1 - s^2) + N * h * s) / E
end
function protocols(out, results)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7), sharey=true, layout="constrained")
    n20 = filter(r -> r.D == 128 && r.coupling == "exchange", [sweep(joinpath(results, "compare_n20")); sweep(joinpath(results, "random_times"))])
    for (j, (file, θ, name)) in enumerate((("0.1667", 1 / 6, "\\pi/6"), ("0.28", 0.28, "0.28\\pi"), ("0.3333", 0.3333, "\\pi/3")))
        ax, table = axes[j-1], rows(joinpath(results, "compare_methods", "3_$file.csv"))
        for (color, p, dy) in ((COLORS[1], 3e-4, -0.13), (COLORS[2], 1e-3, 0.13)), (i, (protocol, _)) in enumerate(PROTOCOLS)
            best(coupling) = minimum(r.e for r in table if r.coupling == coupling && r.p_2 == p && r.protocol == protocol)
            ax.plot(best("exchange"), i + dy, "o", color=color); ax.plot(best("exchange, one ancilla"), i + dy, "o", color=color, mfc="white")
            for r in n20
                kind(r) == i && r.p_2 == p && near(r.θ, θ) && r.f in ("Constant", "StepFilter") && ax.plot(r.e, i + dy, "D", color=color, ms=4.5, mec="k", mew=0.7)
            end
        end
        ax.axvline(product_state(3, θ), color="0.5", lw=0.9, ls="--"); j == 1 || ax.axvline(product_state(20, θ), color="0.2", lw=0.9, ls=":")
        ax.set(xscale="log", xlim=(0.017, 0.4), xlabel="steady state \$e\$", title="\$\\theta=$name\$")
        log_ticks(ax, "x", [0.02, 0.05, 0.1, 0.2], ["0.02", "0.05", "0.1", "0.2"]); ax.tick_params(axis="y", which="minor", left=false, right=false)
    end
    axes[0].set_yticks(1:length(PROTOCOLS), last.(collect(PROTOCOLS))); axes[0].invert_yaxis()
    L = plt.matplotlib.lines.Line2D
    entry(marker, color, face, label; ls="none") = L([], []; marker, color, mfc=face, ls, ms=4, label)
    fig.legend(handles=pylist([entry("s", COLORS[1], COLORS[1], "\$p_2=3\\times10^{-4}\$"), entry("s", COLORS[2], COLORS[2], "\$p_2=10^{-3}\$"), entry("o", "k", "k", "\$N=3\$, \$N\$ ancillas"),
                               entry("o", "k", "white", "\$N=3\$, one ancilla"), entry("D", "k", "k", "\$N=20\$, \$N\$ ancillas"),
                               entry("none", "0.5", "k", "product state, \$N=3\$"; ls="--"), entry("none", "0.2", "k", "\$N=20\$"; ls=":")]), loc="outside lower center", ncol=7, columnspacing=1.0, handletextpad=0.3)
    save(fig, out, "protocols")
end

"""One row per protocol and one panel per `θ`. A series is `(label, value)`, where `value(table, protocol)` is the plotted `e`."""
function rows_of_protocols(out, results, name, series)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.0), sharey=true, layout="constrained")
    for (j, (file, θ, title)) in enumerate((("0.1667", 1 / 6, "\\pi/6"), ("0.28", 0.28, "0.28\\pi"), ("0.3333", 0.3333, "\\pi/3")))
        ax, table = axes[j-1], rows(joinpath(results, "compare_methods", "3_$file.csv"))
        for (c, (_, value)) in enumerate(series), (i, (protocol, _)) in enumerate(PROTOCOLS)
            ax.plot(value(table, protocol), i, "o", color=COLORS[c], ms=5)
        end
        ax.axvline(product_state(3, θ), color="0.5", lw=0.9, ls="--")
        protocol_axis(ax, title)
    end
    axes[0].set_yticks(1:length(PROTOCOLS), last.(collect(PROTOCOLS))); axes[0].invert_yaxis()
    L = plt.matplotlib.lines.Line2D
    points = [L([], []; marker="o", ls="none", color=COLORS[c], label) for (c, (label, _)) in enumerate(series)]
    fig.legend(handles=pylist([points; L([], []; ls="--", color="0.5", label="product state, \$N=3\$")]), loc="outside lower center", ncol=6, columnspacing=1.2, handletextpad=0.3)
    save(fig, out, name)
end
"""The lowest `column` that a protocol reaches on the grid of angles, `t` and `tau`."""
lowest(table, protocol, coupling, p_2, column) = minimum(getfield(r, column) for r in table if r.protocol == protocol && r.coupling == coupling && r.p_2 == p_2)

"""All protocols at `N = 40`, each at its best angle and `t` (circles), and repeated at larger `D` for `N = 40` and 100."""
function large(out, results)
    grid, best = sweep(joinpath(results, "compare_large")), sweep(joinpath(results, "compare_large_best"))
    isempty(grid) && return
    errors = ((3e-4, "\$p_2=3\\times10^{-4}\$"), (1e-3, "\$p_2=10^{-3}\$"), (3e-3, "\$p_2=3\\times10^{-3}\$"))
    index = Dict(first.(collect(PROTOCOLS)) .=> 1:length(PROTOCOLS))
    lowest_e(θ, protocol, p) = minimum(r.e for r in grid if near(r.θ, θ) && r.p_2 == p && kind(r) == index[protocol]; init=NaN)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.0), sharey=true, layout="constrained")
    for (j, (θ, title)) in enumerate(((1 / 6, "\\pi/6"), (0.28, "0.28\\pi"), (1 / 3, "\\pi/3")))
        ax = axes[j-1]
        for (c, (p, _)) in enumerate(errors)
            for (N, marker, face) in ((40, "o", COLORS[c]), (100, "D", "white"))
                for i in values(index)      # the lowest of the settings that were repeated
                    e = [r.e for r in best if r.N == N && r.p_2 == p && near(r.θ, θ) && kind(r) == i]
                    isempty(e) || ax.plot(minimum(e), i, marker, color=COLORS[c], mfc=face, ms=N == 40 ? 5 : 6, zorder=N == 40 ? 3 : 2)
                end
            end
            isempty(best) && foreach(((protocol, i),) -> ax.plot(lowest_e(θ, protocol, p), i, "o", color=COLORS[c], ms=5), collect(index))
        end
        ax.axvline(product_state(40, θ), color="0.5", lw=0.9, ls="--")
        protocol_axis(ax, title)
    end
    axes[0].set_yticks(1:length(PROTOCOLS), last.(collect(PROTOCOLS))); axes[0].invert_yaxis()
    L = plt.matplotlib.lines.Line2D
    handles = [[L([], []; marker="s", ls="none", color=COLORS[c], label) for (c, (_, label)) in enumerate(errors)];
               L([], []; marker="o", ls="none", color="k", label="\$N=40\$"); isempty(best) ? [] : [L([], []; marker="D", ls="none", color="k", mfc="white", label="\$N=100\$")];
               L([], []; ls="--", color="0.5", label="product state, \$N=40\$")]
    fig.legend(handles=pylist(handles), loc="outside lower center", ncol=6, columnspacing=1.2, handletextpad=0.3)
    save(fig, out, "large")
end

"""Which protocol suffers least from gate errors: the lowest `e` against `p_2`, and `χ = de/dp_2` against the cycle time at one coupling angle."""
function resilience(out, results; angle=1.5)
    grid, best = sweep(joinpath(results, "compare_large")), sweep(joinpath(results, "compare_large_best"))
    colors, markers = ("#D55E00", "#E69F00", "#0072B2", "#009E73", "#56B4E9", "#999999", "#CC79A7", "#7B3F61"), ("o", "o", "s", "D", "^", "^", "v", "v")
    random = (1, 2, 6)                                             # random Δ: open symbols
    style(i) = (; marker=markers[i], color=colors[i], mfc=i in random ? "white" : colors[i], ms=4, lw=1.1)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.1), layout="constrained")
    for (j, (θ, title)) in enumerate(((1 / 3, "\\pi/3"), (0.28, "0.28\\pi")))
        ax = axes[j-1]
        for (i, (_, label)) in enumerate(PROTOCOLS)
            mine = filter(r -> r.N == 40 && near(r.θ, θ) && kind(r) == i, best)
            p = sort(unique(r.p_2 for r in mine))
            ax.loglog(p, [minimum(r.e for r in mine if r.p_2 == x) for x in p]; label=j == 1 ? label : nothing, style(i)...)
        end
        ax.axhline(product_state(40, θ), color="0.5", lw=0.9, ls="--")
        ax.set(xlabel="two-spin gate error \$p_2\$", ylabel="lowest \$e\$", title="\$\\theta=$title\$, \$N=40\$"); letter(ax, "ab"[j:j])
        log_ticks(ax, "x", [3e-4, 1e-3, 3e-3], ["\$3\\times10^{-4}\$", "\$10^{-3}\$", "\$3\\times10^{-3}\$"]); log_ticks(ax, "y", [0.03, 0.05, 0.1, 0.2], ["0.03", "0.05", "0.1", "0.2"])
    end
    for i in eachindex(PROTOCOLS)
        mine = filter(r -> near(r.θ, 1 / 3) && kind(r) == i && isapprox(r.f == "Constant" ? r.g * r.t : r.g, angle; atol=1e-6), grid)
        t = sort(unique(r.t for r in mine))
        e(t, p) = only(r.e for r in mine if r.t == t && r.p_2 == p)
        axes[2].plot(t, [(e(x, 1e-3) - e(x, 3e-4)) / 7e-4 for x in t]; style(i)...)
    end
    axes[2].set(xlabel="cycle time \$t\$", ylabel="\$\\chi=\\Delta e/\\Delta p_2\$", title="\$\\theta=\\pi/3\$, equal angle and \$t\$", ylim=(0, nothing)); letter(axes[2], "c")
    fig.legend(loc="outside lower center", ncol=4, columnspacing=1.2, handletextpad=0.4)
    save(fig, out, "resilience")
end

"""Cooling against circuits that prepare the state once, at equal gate errors, and what happens to that state afterwards."""
function preparation(out, results)
    folder = joinpath(results, "preparation")
    text = readdlm(joinpath(folder, "circuits.csv"), ','; skipstart=1)
    best = sweep(joinpath(results, "compare_large_best"))
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7), layout="constrained")
    ps = [3e-4, 1e-3, 3e-3]
    for (j, (θ, title)) in enumerate(((1 / 3, "\\pi/3"), (0.28, "0.28\\pi")))
        lowest_of(column, p) = minimum(text[i, column] for i in axes_of(text) if near(text[i, 1], θ) && text[i, 2] == p)
        cooled(p) = minimum(r.e for r in best if r.N == 40 && near(r.θ, θ) && r.p_2 == p)
        ax = axes[j-1]
        for (y, label, marker, color) in ((cooled, "cooling, steady state", "o", COLORS[1]), (p -> lowest_of(6, p), "ramp", "s", COLORS[2]), (p -> lowest_of(8, p), "variational", "D", COLORS[3]))
            ax.loglog(ps, y.(ps), "-"; marker, color, ms=4, label)
        end
        ax.axhline(product_state(40, θ), color="0.5", lw=0.9, ls="--", label="product state")
        ax.set(xlabel="two-spin gate error \$p_2\$", ylabel="lowest \$e\$", title="\$\\theta=$title\$, \$N=40\$", ylim=(0.002, 0.4)); letter(ax, "ab"[j:j])
        log_ticks(ax, "x", ps, ["\$3\\times10^{-4}\$", "\$10^{-3}\$", "\$3\\times10^{-3}\$"])
    end
    axes[0].legend(loc="upper right", fontsize=5.5)
    hold = readdlm(joinpath(folder, "hold.csv"), ','; skipstart=1)
    for (kind, D, label, color) in (("ramp free", 32, "ramp, then \$H_S\$ alone", COLORS[2]), ("ramp cool", 16, "ramp, then cooling", COLORS[3]), ("cool only", 16, "cooling from the start", COLORS[1])), (p, style) in ((3e-4, "-"), (1e-3, "--"))
        mine = [i for i in axes_of(hold) if near(hold[i, 1], 1 / 3) && hold[i, 2] == p && hold[i, 3] == kind && hold[i, 4] == D]
        axes[2].semilogy(hold[mine, 5], hold[mine, 6], style; color, lw=1.1, label=p == 3e-4 ? label : nothing)
    end
    axes[2].set(xlabel="rounds of two-spin gates", ylabel="\$e\$", title="\$\\theta=\\pi/3\$, \$N=40\$", ylim=(0.004, 3)); letter(axes[2], "c"); axes[2].legend(loc="upper right", fontsize=5.5)
    save(fig, out, "preparation")
end
axes_of(table) = Base.axes(table, 1)

"""All protocols as circuits with the same gate errors: steady states, and `e` after 100 rounds of two-spin gates."""
function digital(out, results)
    errors = ((3e-4, "\$p_2=3\\times10^{-4}\$"), (1e-3, "\$p_2=10^{-3}\$"), (3e-3, "\$p_2=3\\times10^{-3}\$"))
    steady(coupling) = [(label, (table, protocol) -> lowest(table, protocol, coupling, p, :e)) for (p, label) in errors]
    rows_of_protocols(out, results, "n_ancillas", steady("exchange"))
    rows_of_protocols(out, results, "one_ancilla", steady("exchange, one ancilla"))
    rows_of_protocols(out, results, "gate_budget", [(label, (table, protocol) -> lowest(table, protocol, coupling, 1e-3, :e_100))
                                                    for (label, coupling) in (("\$N\$ ancillas", "exchange"), ("one ancilla", "exchange, one ancilla"))])
end

function error_law(out, results)
    budget = reduce(vcat, rows.(readdir(joinpath(results, "error_budget"); join=true)))
    at(N, T, error; θ=0.3333) = sort(filter(r -> r.N == N && r.T == T && r.θ == θ && r.error == error, budget); by=r -> r.p)
    e_0(N, T) = only(at(N, T, "none")).e
    χ(N, T, error) = (r = at(N, T, error)[1]; (r.e - e_0(N, T)) / r.p)
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.9), layout="constrained")
    ax = axes[0, 0]
    for (color, marker, error) in zip(COLORS, ("o", "s", "^", "v", "D"), ("two-spin phase damping", "two-spin depolarizing", "one-spin depolarizing", "two-spin amplitude damping", "bath reset"))
        r = at(3, 0.0, error)
        p = [x.p for x in r]
        ax.loglog(p, [x.e for x in r] .- e_0(3, 0.0), marker, color=color, label=replace(error, "two-spin " => "two-spin, ", "one-spin " => "one-spin, "))
        ax.loglog(p, χ(3, 0.0, error) .* p, color=color, lw=0.8)
    end
    ax.set(xlabel="error probability \$p\$", ylabel="\$e-e_0\$", ylim=(1e-5, 2)); ax.legend(loc="lower right"); letter(ax, "a")
    ax, law = axes[0, 1], sweep(joinpath(results, "noise_law"))
    ax.plot(2:4, [χ(N, 0.0, "two-spin depolarizing") for N in 2:4], "o", color=COLORS[2], label="exact")
    for (D, face) in ((32, "white"), (64, COLORS[1]))
        r = sort(filter(r -> r.D == D && r.p_2 == 3e-4, law); by=r -> r.N)
        zero(N) = only(x.e for x in law if x.D == D && x.N == N && x.p_2 == 0)
        r = filter(x -> any(y -> y.D == D && y.N == x.N && y.p_2 == 0, law), r)
        isempty(r) || ax.plot([x.N for x in r], [(x.e - zero(x.N)) / x.p_2 for x in r], "s", color=COLORS[1], mfc=face, label="MPO, \$D=$D\$")
    end
    ax.set(xscale="log", xlabel="\$N\$", ylabel="\$\\chi\$, two-spin depolarizing", ylim=(0, 80)); ax.legend(loc="lower right"); letter(ax, "b")
    log_ticks(ax, "x", [2, 4, 10, 20, 40], ["2", "4", "10", "20", "40"])
    ax = axes[1, 0]
    ax.plot([0, 105], [0, 105], color="0.6", lw=0.8)
    for T in (0.25, 0.5, 1.0, 1.5)
        ax.plot(4 * 6 / T, χ(3, T, "two-spin depolarizing") * only(at(3, T, "none")).α, "o", color=COLORS[3], label=T == 1 ? "Floquet target, period \$T\$" : nothing)
        ax.annotate("\$T=$T\$", (4 * 6 / T, χ(3, T, "two-spin depolarizing") * only(at(3, T, "none")).α), xytext=(4, -9), textcoords="offset points", fontsize=6.5)
    end
    for N in 2:4
        ax.plot(26, χ(N, 0.0, "two-spin depolarizing") * only(at(N, 0.0, "none")).α, "s", color=COLORS[2], mfc="white", label=N == 2 ? "target \$H_S\$, \$N=2,3,4\$" : nothing)
    end
    ax.set(xlabel="rounds of two-spin gates per cycle \$n_g\$", ylabel="\$\\chi\\,\\alpha\$", xlim=(0, 125), ylim=(0, 110)); ax.legend(loc="lower right"); letter(ax, "c")
    ax, N = axes[1, 1], 4:100
    σ² = 3 * only(r for r in at(3, 0.0, "two-spin depolarizing") if r.p == 1e-3).σ^2          # N σ² is constant for a local energy
    ax.semilogy(N, 2σ² ./ (N .* 0.01^2), color=COLORS[1])
    ax.text(97, 3e3, "cooling: energy to \$\\delta e=0.01\$", color=COLORS[1], fontsize=6.5, ha="right")
    for (p, style, x) in ((3e-3, "-", 47), (2e-3, "--", 68))
        ax.semilogy(N, (1 - p) .^ (-2 .* N .* 80), color=COLORS[2], ls=style)
        ax.text(x, (1 - p)^(-2 * x * 80) * (p > 2.5e-3 ? 30 : 1e-3), "\$p=$p\$", color=COLORS[2], fontsize=6.5, ha=p > 2.5e-3 ? "right" : "left")
    end
    ax.text(16, 1e17, "echo of 2303.08461,\ndepth 80", color=COLORS[2], fontsize=6.5)
    ax.set(xlabel="\$N\$", ylabel="shots", ylim=(10, 1e20), xlim=(4, 100)); letter(ax, "d")
    save(fig, out, "error_law")
end

"""`e` as (cycle, trajectory) for every method and `D` of scripts/validate_methods.jl at `t = 5`."""
function curves(results, N, κ)
    table = rows(joinpath(results, "validation", "$(N)_$(κ)_5.0.csv")); n = Int(maximum(r.n for r in table)) + 1
    return Dict((x.method, Int(x.D)) => reshape([r.e for r in table if r.method == x.method && r.D == x.D], n, :) for x in table if x.n == 0 && x.trajectory == 1)
end

# Steady state against D for both methods, n > 50
function truncation(out, results)
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.9), layout="constrained")
    for (i, (κ, noise)) in enumerate((("0.0", "no noise"), ("0.001", "\$\\kappa=10^{-3}\$"))), (N, filled) in ((20, true), (100, false))
        table = curves(results, N, κ)
        for (method, label, marker, color) in (("trajectories", "MPS trajectories", "o", COLORS[2]), ("MPO", "MPO", "s", COLORS[1]))
            Ds = sort([D for (name, D) in keys(table) if name == method])
            late = [vec(mean(table[method, D][end÷2+1:end, :]; dims=1)) for D in Ds]
            δ = [length(x) > 1 ? std(x) / √length(x) : 0.0 for x in late]
            axes[i-1].errorbar(Ds, mean.(late), δ, fmt="-" * marker, ms=4, lw=0.9, color=color, mfc=filled ? color : "white", label="$label, \$N=$N\$")
        end
        axes[i-1].set_xscale("log", base=2)
        axes[i-1].set(xlabel="\$D\$", ylabel="steady-state \$e\$", title=noise)
    end
    axes[0].set_ylim(bottom=0); fig.legend(axes[0].get_legend_handles_labels()..., loc="outside lower center", ncols=2, fontsize=6.5)
    save(fig, out, "truncation")
end

"""
Trajectories against the MPO and the exact density matrix for the same `Δ_r` and `t_m`, from scripts/validate_methods.jl. Rows: noise.
Columns: single trajectories and their mean at `N = 4`; its error against `M`; both methods at `N = 100`.
"""
function validation(out, results)
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.2), layout="constrained")
    for (i, (κ, noise)) in enumerate((("0.0", "no noise"), ("0.001", "\$\\kappa=10^{-3}\$")))
        small, large = curves(results, 4, κ), curves(results, 100, κ)
        exact, runs, mpo = small["exact", 0][:, 1], small["trajectories", 16], small["MPO", 64][:, 1]
        n, M = 0:length(exact)-1, size(runs, 2)
        ax = axes[i-1, 0]
        foreach(k -> ax.plot(n, runs[:, k], color="0.8", lw=0.4, label=k == 1 ? "single trajectories" : nothing), 1:20)
        ax.errorbar(n[1:5:end], vec(mean(runs; dims=2))[1:5:end], vec(std(runs; dims=2))[1:5:end] ./ √M, fmt="o", ms=3, color=COLORS[2], label="mean, \$M=$M\$")
        ax.plot(n, exact, color="k", lw=1, label="ED"); ax.plot(n[3:5:end], mpo[3:5:end], "x", ms=3.5, color=COLORS[1], label="MPO")
        ax.set(xlabel="\$n\$", ylabel="\$e\$", title="\$N=4\$, $noise"); ax.legend(loc="upper right")
        ax, late = axes[i-1, 1], length(exact)÷2+1:length(exact)
        Ms = [2^j for j in 2:9 if 2^j <= M]
        # root mean square over disjoint groups of m trajectories and over the second half of the cycles
        rms(m) = √mean(abs2(mean(runs[l, k+1:k+m]) - exact[l]) for k in 0:m:M-m for l in late)
        ax.loglog(Ms, rms.(Ms), "o", color=COLORS[2], label="mean of \$M\$ \$-\$ ED")
        ax.loglog(Ms, √mean(var(runs[l, :]) for l in late) ./ sqrt.(Ms), color="k", lw=0.9, label="\$\\sigma/\\sqrt{M}\$")
        ax.axhline(√mean(abs2, mpo[late] .- exact[late]), color=COLORS[1], ls="--", lw=0.9, label="MPO \$-\$ ED")
        ax.set(xlabel="\$M\$", ylabel="rms error of \$e\$", title="\$N=4\$, \$n>$(length(exact) ÷ 2)\$"); ax.legend(loc="best")
        ax = axes[i-1, 2]
        Ds(method) = sort([D for (name, D) in keys(large) if name == method])
        for (color, D) in zip(("#FDBE85", "#FD8D3C", "#D55E00", "#7F2704"), Ds("trajectories"))
            r = large["trajectories", D]; x = vec(mean(r; dims=2)); δ = vec(std(r; dims=2)) ./ √size(r, 2)
            ax.fill_between(0:length(x)-1, x .- δ, x .+ δ, color=color, alpha=0.3, lw=0); ax.plot(0:length(x)-1, x, color=color, lw=1, label="MPS, \$D=$D\$")
        end
        for (color, D, style) in zip(("#9ECAE1", "#4292C6", "#08306B"), Ds("MPO"), (":", "--", "-"))
            x = large["MPO", D][:, 1]; ax.plot(0:length(x)-1, x, style, color=color, lw=1.1, label="MPO, \$D=$D\$")
        end
        ax.set(xlabel="\$n\$", ylabel="\$e\$", yscale="log", title="\$N=100\$, $noise", ylim=((3e-4, 20), (0.05, 4))[i]); ax.legend(loc="upper right", ncol=2, fontsize=5.5)
    end
    save(fig, out, "validation")
end

function main(out, results, selection...)
    plt.rcParams.update(RC)
    mkpath(out)
    figures = (random_times, protocols, digital, large, resilience, preparation, error_law, validation, truncation)
    foreach(f -> f(out, results), isempty(selection) ? figures : filter(f -> string(f) in selection, figures))
end
main(ARGS...)
